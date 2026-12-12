"""Summaries and figures for the regional-pretraining experiments (Part III).

  results/regional_summary.csv   per model and horizon: MAE of the seed ensemble, seed mean +- sd,
                                 extreme-hour recall / F1, PICP, skill vs persistence (test, test2)
  results/regional_scaling.csv   data-scaling curve: number of regional sites -> MAE at 6/12/24 h
  results/regional_dm.csv        Diebold-Mariano: reg_ft vs smogcast / lgbm / lgbm_pooled
  reports/figures/regional_scaling.png, regional_sites_map.png

Run after scripts/stage4_regional.sh and `python -m src.evaluate --split test|test2`:
    python -m src.regional_report
"""
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import RESULTS, ROOT, LAHORE  # noqa: E402

FIG = ROOT / "reports" / "figures"
ACCENT, INK, MUTED, WARM = "#1f4e79", "#222222", "#9ca3af", "#b45309"

MODELS = ["persistence", "lgbm", "lgbm_pooled", "lgbm_pooled_ft", "smogcast", "reg_ft_zeroshot", "reg_joint", "reg_ft",
          "gru", "reg_ft_gru", "reg_ft_d128", "blend_smogcast_lgbm", "blend_reg_ft_lgbm", "blend_reg_ft_lgbm_pooled"]
SCALING = [(0, "smogcast", "lgbm"), (4, "reg_ft_n4", "lgbm_pooled4"), (8, "reg_ft_n8", "lgbm_pooled8"),
           (16, "reg_ft_n16", "lgbm_pooled16"), (-1, "reg_ft", "lgbm_pooled")]


def leaderboard(split):
    return pd.read_csv(RESULTS / f"leaderboard_{split}.csv")


def summary():
    rows = []
    for split in ("test", "test2"):
        lb = leaderboard(split)
        for m in MODELS:
            for _, r in lb[lb.model == m].iterrows():
                rows.append({"split": split, "model": m, "h": int(r.h), "seeds": int(r.seeds),
                             "MAE": r.MAE, "MAE_lo": r.MAE_lo, "MAE_hi": r.MAE_hi,
                             "MAE_seed_mean": r.get("MAE_seed_mean"), "MAE_seed_sd": r.get("MAE_seed_sd"),
                             "ext_recall": r.ext_recall, "ext_F1": r.ext_F1, "PICP": r.get("PICP"),
                             "skill": r.skill_vs_persistence})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "regional_summary.csv", index=False)
    return out


def scaling():
    n_all = len(json.loads((RESULTS / "regional_sites.json").read_text())["sites"])
    rows = []
    for split in ("test", "test2"):
        lb = leaderboard(split)
        for n, nn, tree in SCALING:
            for h in (6, 12, 24):
                r = {"split": split, "sites": n_all if n < 0 else n, "h": h}
                for key, m in (("nn", nn), ("tree", tree)):
                    x = lb[(lb.model == m) & (lb.h == h)]
                    r[f"{key}_MAE"] = float(x.MAE.iloc[0]) if len(x) else np.nan
                    r[f"{key}_sd"] = float(x.MAE_seed_sd.iloc[0]) if len(x) and "MAE_seed_sd" in x else np.nan
                rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(RESULTS / "regional_scaling.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=False)
    for row, (split, name) in enumerate((("test", "2024-25 (reference)"), ("test2", "2025-26 (network)"))):
        s = S[S.split == split]
        for ax, h in zip(axes[row], (6, 12, 24)):
            g = s[s.h == h].sort_values("sites")
            ax.errorbar(g.sites, g.nn_MAE, yerr=g.nn_sd.fillna(0), color=ACCENT, marker="o", ms=4, lw=1.6,
                        capsize=2, label="SmogCast (pretrain + fine-tune)")
            ax.plot(g.sites, g.tree_MAE, color=WARM, marker="s", ms=4, lw=1.4, ls="--", label="LightGBM (pooled)")
            ax.set_title(f"{name}, +{h} h", fontsize=9, loc="left")
            if row == 1:
                ax.set_xlabel("regional sites added (nearest first)", fontsize=8)
            ax.set_xticks([0, 4, 8, 16, 24])
            ax.tick_params(labelsize=7.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[row][0].set_ylabel("MAE (µg/m³)", fontsize=8)
    axes[1][2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "regional_scaling.png", dpi=200)
    plt.close(fig)
    return S


def sites_map():
    sites = pd.read_csv(RESULTS / "regional_sites_summary.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    sz = 8 + 60 * sites.winter_valid_hours / sites.winter_valid_hours.max()
    ax.scatter(sites.lon, sites.lat, s=sz, color=ACCENT, alpha=.75, lw=0, label="pretraining monitors")
    ax.scatter([LAHORE["lon"]], [LAHORE["lat"]], marker="*", s=160, color=WARM, label="Lahore (target)")
    for lon, lat, name in ((73.05, 33.71, "Islamabad"), (71.54, 34.00, "Peshawar")):
        ax.scatter([lon], [lat], marker="x", s=30, color=INK)
        ax.annotate(name, (lon, lat), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("longitude (°E)", fontsize=8)
    ax.set_ylabel("latitude (°N)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_aspect(1 / np.cos(np.radians(29)))
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Marker size = winter hours available before 2023-07", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "regional_sites_map.png", dpi=200)
    plt.close(fig)


def dm():
    out = []
    for split in ("test", "test2"):
        d = pd.read_csv(RESULTS / f"dm_tests_{split}.csv")
        out.append(d[d.model.isin(["reg_ft", "reg_joint", "reg_ft_zeroshot", "lgbm_pooled", "reg_ft_gru",
                                   "blend_reg_ft_lgbm", "blend_reg_ft_lgbm_pooled", "lgbm_pooled_ft"])].assign(split=split))
    D = pd.concat(out)
    D.to_csv(RESULTS / "regional_dm.csv", index=False)
    return D


def main():
    S = summary()
    scaling()
    sites_map()
    dm()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(S[S.h == 24].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
