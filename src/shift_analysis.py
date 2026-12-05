"""Why do models trained on the reference monitor lose ground on the 2025-26 network season?

Compares the TARGET series of the test season (single BAM-1020 monitor) with the test-2 season
(median of ~20 calibrated low-cost sensors), and each model's bias on both:

  level      mean / median / share of hours > 250
  smoothness std of hour-to-hour and 24-h changes in log PM2.5, lag-1 and lag-24 autocorrelation
  bias       mean(q50 - y) per model and horizon (negative = under-prediction)

A spatial median of many sensors is smoother than one point monitor, which makes persistence
relatively stronger. A level/variance mismatch shows up as systematic bias.

Run: python -m src.shift_analysis
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS, SPLITS
from src.evaluate import load, ensemble


def target_stats(s):
    ls = np.log1p(s)
    d1, d24 = ls.diff(), ls.diff(24)
    return {"hours_observed": int(s.notna().sum()), "mean": s.mean(), "median": s.median(),
            "p95": s.quantile(.95), "share_gt250": (s > 250).mean() if s.notna().any() else np.nan,
            "std_dlog_1h": d1.std(), "std_dlog_24h": d24.std(),
            "acf_lag1": ls.autocorr(1), "acf_lag24": ls.autocorr(24)}


def main():
    a = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    b = pd.read_parquet(PROCESSED / "lahore_network_hourly.parquet")
    rows = []
    for name, df, split in (("test 2024-25 (BAM-1020)", a, "test"), ("test-2 2025-26 (network)", b, "test2")):
        s = df.loc[df.split == split, "pm25"]
        rows.append({"season": name, **target_stats(s)})
    # Same months, same network, before/after the reference monitor stopped: is the gap the season or
    # the sensor? The bridge Clarity node overlaps both; the network starts 2025-05, so we can only
    # compare seasons, which we state plainly in the report.
    T = pd.DataFrame(rows).set_index("season").T
    T.to_csv(RESULTS / "domain_shift_target.csv")
    print(T.round(3))

    bias = []
    for split in ("test", "test2"):
        groups = load(split)
        for m in ("persistence", "lgbm", "gru", "smogcast", "blend_smogcast_lgbm", "abl_A8_upwind", "lgbm_upwind"):
            if m not in groups:
                continue
            f = ensemble(groups[m])
            for h, g in f.groupby("h"):
                ok = np.isfinite(g.y) & np.isfinite(g.q50)
                bias.append({"split": split, "model": m, "h": h, "bias": float((g.q50 - g.y)[ok].mean()),
                             "MAE": float((g.q50 - g.y)[ok].abs().mean()), "n": int(ok.sum())})
    # How much 24-h-ahead information do the upwind monitors carry beyond Lahore's own value?
    if "up_med" in b:
        t2 = b[b.split == "test2"]
        y = np.log1p(t2.pm25)

        def corr(x, yy):
            m = x.notna() & yy.notna()
            return float(np.corrcoef(x[m], yy[m])[0, 1])
        sig = {"upwind_median_vs_lahore_24h_later": corr(t2.up_med, y.shift(-24)),
               "lahore_now_vs_lahore_24h_later": corr(y, y.shift(-24)),
               "upwind_coverage_by_split": {k: float(a.loc[a.split == k, "up_med"].notna().mean())
                                            for k in ("train", "val", "test")} | {
                   "test2": float(t2.up_med.notna().mean())}}
        (RESULTS / "upwind_signal.json").write_text(json.dumps(sig, indent=1))
        print(sig)

    # Fire features: does the wind-alignment term add signal over raw regional fire activity?
    fcols = [c for c in a.columns if c.startswith("fire_")]
    if fcols:
        y = np.log1p(a.pm25)
        fsig = {}
        for c in fcols:
            m = a[c].notna() & y.shift(-24).notna()
            fsig[c] = float(np.corrcoef(a[c][m], y.shift(-24)[m])[0, 1])
        nov = a[a.index.month == 11]
        fsig["nov_mean_log_frp48_india_by_year"] = {
            int(k): float(v) for k, v in nov.groupby(nov.index.year)["fire_frp48_india_punjab_haryana"].mean().items()}
        (RESULTS / "fire_signal.json").write_text(json.dumps(fsig, indent=1))
        print(fsig)

    B = pd.DataFrame(bias)
    B.to_csv(RESULTS / "domain_shift_bias.csv", index=False)
    print(B[B.h == 24].pivot_table(index="model", columns="split", values=["bias", "MAE"]).round(1))


if __name__ == "__main__":
    main()
