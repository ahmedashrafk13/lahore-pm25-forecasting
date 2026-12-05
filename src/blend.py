"""Neural + tree blend, weight chosen on VALIDATION only, then frozen for test and test2.

For each horizon h, the blended quantile is a convex combination (quantile averaging, i.e.
"Vincentisation") of two models' quantiles:
    q_blend = w_h * q_A + (1 - w_h) * q_B,   w_h in {0, 0.1, ..., 1}
w_h minimises validation MAE of the median. Averaging quantiles of two models keeps the
ordering q05 <= q50 <= q95, so no re-sorting is needed.

Caveat (reported): both members used the validation season for early stopping, so validation
errors are slightly optimistic for both; this affects the choice of w, never the test score.

Run: python -m src.blend --a smogcast --b lgbm
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import RESULTS
from src.evaluate import ensemble

PRED = RESULTS / "preds"


def load(name, split):
    files = sorted(PRED.glob(f"{name}__s*__{split}.parquet")) or sorted(PRED.glob(f"{name}__{split}.parquet"))
    if not files:
        raise FileNotFoundError(f"{name} {split}")
    return ensemble([pd.read_parquet(f) for f in files])


def align(a, b):
    m = a.merge(b, on=["t", "h", "y"], suffixes=("_a", "_b"))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="smogcast")
    ap.add_argument("--b", default="lgbm")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"blend_{args.a}_{args.b}"
    va = align(load(args.a, "val"), load(args.b, "val"))
    weights = {}
    for h, g in va.groupby("h"):
        ok = np.isfinite(g.y)
        best = min(np.round(np.arange(0, 1.01, 0.1), 1),
                   key=lambda w: np.mean(np.abs(w * g.q50_a[ok] + (1 - w) * g.q50_b[ok] - g.y[ok])))
        weights[int(h)] = float(best)
    print(f"{name}: validation-selected weight on {args.a} per horizon: {weights}")
    for split in ("val", "test", "test2"):
        try:
            m = align(load(args.a, split), load(args.b, split))
        except FileNotFoundError:
            continue
        w = m.h.map(weights).to_numpy()
        out = m[["t", "h", "y"]].copy()
        for q in ("q05", "q50", "q95"):
            out[q] = w * m[f"{q}_a"] + (1 - w) * m[f"{q}_b"]
        out.to_parquet(PRED / f"{name}__{split}.parquet")
    (RESULTS / f"{name}_weights.json").write_text(json.dumps(weights, indent=1))


if __name__ == "__main__":
    main()
