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


MAIN_MODELS = ["persistence", "diurnal", "climatology", "cams_raw", "cams_mos", "lgbm", "lstm", "gru", "tcn",
               "transformer", "smogcast", "blend_smogcast_lgbm"]
LABEL = {"persistence": "Persistence", "diurnal": "Same hour yesterday", "climatology": "Climatology",
         "cams_raw": "CAMS raw", "cams_mos": "CAMS + MOS", "lgbm": "LightGBM", "lstm": "LSTM", "gru": "GRU",
         "tcn": "TCN", "transformer": "Transformer", "smogcast": "SmogCast", "blend_smogcast_lgbm": "Blend"}


def calibration_bands(split="test", h=24):
    """Share of observations below q05 / above q95 per pollution band (nominal 5% each)."""
    f = RESULTS / f"error_calibration_{split}.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    c = c[(c.h == h)]
    bands = ["<55", "55-125", "125-250", ">250"]
    models = [m for m in ("lgbm", "gru", "smogcast") if m in set(c.model)]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
    w = 0.8 / len(models)
    colors = {"lgbm": "#f59e0b", "gru": MUTED, "smogcast": ACCENT}
    for ax, col, title in zip(axes, ("below_q05", "above_q95"), ("observed below 5% quantile",
                                                                     "observed above 95% quantile")):
        for i, m in enumerate(models):
            g = c[c.model == m].set_index("band").reindex(bands)
            ax.bar(np.arange(4) + i * w, 100 * g[col], w, color=colors[m], label=LABEL[m])
        ax.axhline(5, color=WARN, lw=.8, ls="--")
        ax.set_xticks(np.arange(4) + 0.4 - w / 2, bands)
        ax.set(title=title, xlabel="observed PM2.5 band (ug/m3)")
    axes[0].set_ylabel("% of hours (nominal 5%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Interval calibration by pollution level, +{h} h", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"calibration_bands_h{h}.png")


def architecture():
    """Block diagram of SmogCast (drawn, not imported, so it matches the code exactly)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.set_xlim(0, 100), ax.set_ylim(0, 40), ax.axis("off"), ax.grid(False)

    def box(x, y, w, h, text, fc="#f3f4f6", fs=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=INK, lw=.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=.8, color=INK))

    box(1, 25, 17, 11, "Past 72 h\nPM2.5 (log), mask m,\ngap length δ,\nweather, calendar")
    box(1, 4, 17, 11, "Issued weather\nforecast t+1..t+24\n(no reanalysis)\n+ calendar")
    box(24, 25, 18, 11, "GRU-D encoder\ninput & hidden decay\nγ = exp(−relu(Wδ+b))", "#dbeafe")
    box(47, 25, 14, 11, "GRU\n(post-encoder)", "#dbeafe")
    box(24, 4, 18, 11, "Query per lead k:\nLinear(forecast)\n+ lead embedding", "#e5e7eb")
    box(47, 4, 14, 11, "Cross-attention\nover 72 encoded\nhours + FFN", "#dbeafe")
    box(66, 4, 15, 11, "Quantile head\nq05 ≤ q50 ≤ q95\n(softplus gaps)", "#e5e7eb")
    box(84, 4, 15, 11, "+ last observed\nlog PM2.5\n(residual output)", "#fef3c7")
    box(66, 25, 33, 11, "Training loss: masked pinball\n(τ = 0.05, 0.5, 0.95) on log1p PM2.5;\n"
                        "missing targets masked, never imputed", fs=6.8)
    arrow(18, 30.5, 24, 30.5), arrow(42, 30.5, 47, 30.5), arrow(18, 9.5, 24, 9.5), arrow(42, 9.5, 47, 9.5)
    arrow(54, 25, 54, 15.5), arrow(61, 9.5, 66, 9.5), arrow(81, 9.5, 84, 9.5)
    ax.text(55.5, 20, "keys/values", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=200)


def leaderboard_plot(split="test"):
    f = RESULTS / f"leaderboard_{split}.csv"
    if not f.exists():
        return
    lb = pd.read_csv(f)
    lb = lb[lb.model.isin(MAIN_MODELS)]
    order = lb[lb.h == 24].sort_values("MAE").model.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, h in zip(axes, (6, 12, 24)):
        g = lb[lb.h == h].set_index("model").reindex(order[::-1])
        ax.barh([LABEL.get(m, m) for m in g.index], g.MAE,
                color=[ACCENT if m == "smogcast" else INK if m.startswith("blend") else MUTED for m in g.index])
        ax.errorbar(g.MAE, [LABEL.get(m, m) for m in g.index], xerr=[g.MAE - g.MAE_lo, g.MAE_hi - g.MAE], fmt="none",
                    ecolor=INK, lw=.7, capsize=2)
        ax.set(title=f"+{h} h", xlabel="MAE (ug/m3)")
    season = {"test": "Test season 2024-25", "test2": "Season 2025-26 (calibrated network)"}[split]
    fig.suptitle(f"{season}: MAE with 95% day-block bootstrap CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"leaderboard_{split}.png")


def main():
    df = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    coverage(df)
    seasonal(df)
    leaderboard_plot()
    leaderboard_plot("test2")
    test_series()
    calibration_bands()
    architecture()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
