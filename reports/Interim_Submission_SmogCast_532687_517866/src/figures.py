"""Report figures -> reports/figures/*.png

Run: python -m src.figures
"""
import json

import pandas as pd  # import pandas/pyarrow before matplotlib (Windows DLL-order issue)
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import PROCESSED, RESULTS, ROOT, EXTREME_THRESHOLD  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
INK, ACCENT, MUTED, WARN = "#1f2937", "#2563eb", "#9ca3af", "#dc2626"


def coverage(df):
    obs = df.pm25_observed.resample("MS").mean()
    tab = pd.DataFrame({"y": obs.index.year, "m": obs.index.month, "v": obs.values}).pivot(
        index="y", columns="m", values="v")
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    im = ax.imshow(tab, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_yticks(range(len(tab)), tab.index)
    for (i, j), v in np.ndenumerate(tab.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.5 else INK)
    ax.grid(False)
    ax.set_title("Share of hours with a valid reference PM2.5 reading")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(FIG / "coverage.png")


def seasonal(df):
    local = df.index.tz_convert("Asia/Karachi")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    m = df.pm25.groupby(local.month).quantile([.1, .5, .9]).unstack()
    axes[0].fill_between(m.index, m[0.1], m[0.9], color=ACCENT, alpha=.15, lw=0)
    axes[0].plot(m.index, m[0.5], color=ACCENT)
    axes[0].axhline(EXTREME_THRESHOLD, color=WARN, lw=.8, ls="--")
    axes[0].set(title="By month (median, 10-90%)", xlabel="month", ylabel="PM2.5 (ug/m3)")
    h = df.pm25.groupby(local.hour).quantile([.1, .5, .9]).unstack()
    axes[1].fill_between(h.index, h[0.1], h[0.9], color=ACCENT, alpha=.15, lw=0)
    axes[1].plot(h.index, h[0.5], color=ACCENT)
    axes[1].set(title="By hour of day (PKT)", xlabel="hour")
    fig.tight_layout()
    fig.savefig(FIG / "seasonal_diurnal.png")


def test_series(models=("persistence", "lgbm", "smogcast"), h=24):
    d = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    seg = d.loc["2024-10-20":"2024-12-10", "pm25"]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.plot(seg.index, seg, color=INK, lw=.8, label="observed")
    colors = [MUTED, "#f59e0b", ACCENT]
    for name, c in zip(models, colors):
        files = sorted((RESULTS / "preds").glob(f"{name}__*test.parquet"))
        files = [f for f in files if f.name.startswith(name + "__")]
        if not files:
            continue
        p = pd.concat([pd.read_parquet(f) for f in files]).groupby(["t", "h"]).mean(numeric_only=True).reset_index()
        p = p[p.h == h]
        p["valid"] = pd.to_datetime(p.t) + pd.Timedelta(hours=h)
        p = p.set_index("valid").sort_index().loc["2024-10-20":"2024-12-10"]
        ax.plot(p.index, p.q50, color=c, lw=.8, label=f"{name} (+{h}h)")
        if name == "smogcast" and "q05" in p:
            ax.fill_between(p.index, p.q05, p.q95, color=c, alpha=.15, lw=0, label="90% interval")
    ax.axhline(EXTREME_THRESHOLD, color=WARN, lw=.6, ls="--")
    ax.set(ylabel="PM2.5 (ug/m3)", title=f"Test season, Nov-2024 episode: {h}-h-ahead forecasts")
    ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / f"test_episode_h{h}.png")


def leaderboard_plot(split="test"):
    f = RESULTS / f"leaderboard_{split}.csv"
    if not f.exists():
        return
    lb = pd.read_csv(f)
    lb = lb[~lb.model.str.startswith("abl_")]
    order = lb[lb.h == 24].sort_values("MAE").model.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, h in zip(axes, (6, 12, 24)):
        g = lb[lb.h == h].set_index("model").reindex(order[::-1])
        ax.barh(g.index, g.MAE, color=[ACCENT if m == "smogcast" else MUTED for m in g.index])
        ax.errorbar(g.MAE, g.index, xerr=[g.MAE - g.MAE_lo, g.MAE_hi - g.MAE], fmt="none",
                    ecolor=INK, lw=.7, capsize=2)
        ax.set(title=f"+{h} h", xlabel="MAE (ug/m3)")
    fig.suptitle("Test season 2024-25: MAE with 95% day-block bootstrap CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"leaderboard_{split}.png")


def main():
    df = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    coverage(df)
    seasonal(df)
    leaderboard_plot()
    test_series()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
