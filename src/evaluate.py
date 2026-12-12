"""Aggregate every prediction file into comparison tables.

  results/leaderboard_<split>.csv     one row per (model, horizon); neural models: mean +- sd over seeds
  results/dm_tests_<split>.csv        Diebold-Mariano: each model vs persistence and vs LightGBM

Run: python -m src.evaluate --split test
"""
import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import RESULTS
from src.metrics import evaluate_frame, diebold_mariano

PRED = RESULTS / "preds"


def load(split):
    groups = defaultdict(list)
    for f in sorted(PRED.glob(f"*__{split}.parquet")):
        name = f.name[: -len(f"__{split}.parquet")]
        m = re.match(r"(.+)__s(\d+)$", name)
        groups[m.group(1) if m else name].append(pd.read_parquet(f))
    return groups


def common_index(groups):
    """Restrict every model to (t, h) pairs that ALL models predicted (CAMS starts 2022-08)."""
    keys = None
    for frames in groups.values():
        k = set(map(tuple, frames[0][["t", "h"]].astype(str).to_numpy()))
        keys = k if keys is None else keys & k
    return keys


def ensemble(frames):
    """Seed-average of the quantiles (a cheap, honest ensemble)."""
    base = frames[0][["t", "h", "y"]].copy()
    for c in ("q05", "q50", "q95"):
        if c in frames[0]:
            base[c] = np.mean([f[c].to_numpy() for f in frames], 0)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--all-pairs", action="store_true", help="do not restrict to common (t,h)")
    a = ap.parse_args()
    groups = load(a.split)
    if not a.all_pairs:
        keys = common_index(groups)
        for k, frames in groups.items():
            groups[k] = [f[[tuple(x) in keys for x in f[["t", "h"]].astype(str).to_numpy()]]
                         .sort_values(["h", "t"]).reset_index(drop=True) for f in frames]
    rows = []
    for name, frames in groups.items():
        per_seed = [evaluate_frame(f).set_index("h") for f in frames]
        ev = evaluate_frame(ensemble(frames)).set_index("h") if len(frames) > 1 else per_seed[0]
        for h in ev.index:
            r = {"model": name, "h": h, "seeds": len(frames), **ev.loc[h].to_dict()}
            if len(frames) > 1:
                maes = [p.loc[h, "MAE"] for p in per_seed]
                r["MAE_seed_mean"], r["MAE_seed_sd"] = np.mean(maes), np.std(maes, ddof=1)
            rows.append(r)
    lb = pd.DataFrame(rows)
    pers = lb[lb.model == "persistence"].set_index("h")["MAE"]
    lb["skill_vs_persistence"] = 1 - lb["MAE"] / lb["h"].map(pers)
    lb = lb.sort_values(["h", "MAE"])
    lb.to_csv(RESULTS / f"leaderboard_{a.split}.csv", index=False)

    dm = []
    for ref in ("persistence", "lgbm", "smogcast", "lgbm_pooled", "gru", "blend_smogcast_lgbm", "reg_ft", "blend_reg_ft_lgbm"):
        if ref not in groups:
            continue
        rf = ensemble(groups[ref])
        for name, frames in groups.items():
            if name == ref:
                continue
            f = ensemble(frames)
            for h in sorted(f.h.unique()):
                a_, b_ = f[f.h == h], rf[rf.h == h]
                stat, p = diebold_mariano((a_.q50 - a_.y).to_numpy(), (b_.q50 - b_.y).to_numpy(), h=h)
                dm.append({"model": name, "vs": ref, "h": h, "DM": stat, "p": p})
    pd.DataFrame(dm).to_csv(RESULTS / f"dm_tests_{a.split}.csv", index=False)
    cols = ["model", "h", "seeds", "MAE", "MAE_lo", "MAE_hi", "RMSE", "skill_vs_persistence",
            "ext_recall", "ext_F1", "PICP", "width"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(lb[[c for c in cols if c in lb]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
