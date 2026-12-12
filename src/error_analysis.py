"""Failure-mode and error analysis on the test season.

Breaks every model's error down by physically meaningful regimes (decided BEFORE looking at
the errors, from domain knowledge), measures timing lag, calibration and worst cases.

  regimes   stagnation (shallow BL + calm), rain washout, fog/humid nights, fireworks nights,
            post-outage (issued right after a monitor gap), rapid onset / rapid clearing,
            PM level bands
  lag       lag (h) that maximises correlation between forecast and observation
            (a model that just copies the present shows lag ~ horizon)
  calib     empirical coverage of each quantile, by PM level band
  worst     the 10 worst forecast days for the proposed model, with their weather

Run: python -m src.error_analysis --models persistence,lgbm,gru,smogcast
Outputs: results/error_*.csv, reports/figures/error_*.png
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import PROCESSED, RESULTS, ROOT, EXTREME_THRESHOLD  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PRED = RESULTS / "preds"


def load_preds(name, split="test"):
    files = [f for f in PRED.glob(f"{name}__*{split}.parquet")
             if f.name.startswith(name + "__") and f.name.endswith(f"__{split}.parquet")]
    if not files:
        return None
    p = pd.concat([pd.read_parquet(f) for f in files])
    p = p.groupby(["t", "h"], as_index=False).mean(numeric_only=True)   # seed ensemble
    p["t"] = pd.to_datetime(p["t"], utc=True)
    return p


def regimes(df):
    """Regime flags at the TARGET hour (what the forecast had to get right) and issue hour."""
    w = df
    local_h = w.index.tz_convert("Asia/Karachi").hour
    night = (local_h >= 19) | (local_h <= 7)
    r = pd.DataFrame(index=w.index)
    r["stagnation"] = (w.w_boundary_layer_height < 150) & (w.w_wind_speed_10m < 5)
    r["rain_washout"] = w.w_precipitation.rolling(6, min_periods=1).sum() > 0.5
    r["humid_night_fog"] = night & (w.w_relative_humidity_2m > 90) & (w.w_wind_speed_10m < 5)
    r["fireworks_night"] = w.ev_shab_e_barat | w.ev_new_year | w.ev_diwali
    r["daytime_mixing"] = ~night & (w.w_boundary_layer_height > 800)
    return r


def analyse(models, split="test", suffix=""):
    table = "lahore_network_hourly" if split == "test2" else "lahore_hourly"
    df = pd.read_parquet(PROCESSED / f"{table}.parquet")
    reg = regimes(df)
    delta_at_issue = (~df.pm25_observed.astype(bool)).astype(int).groupby(df.pm25_observed.cumsum()).cumsum()
    rows, lag_rows, cal_rows = [], [], []
    preds = {m: load_preds(m, split) for m in models}
    preds = {m: p for m, p in preds.items() if p is not None}
    # restrict to common (t,h)
    keys = None
    for p in preds.values():
        k = set(zip(p.t, p.h))
        keys = k if keys is None else keys & k
    for m, p in preds.items():
        p = p[[(a, b) in keys for a, b in zip(p.t, p.h)]].copy()
        p["valid"] = p.t + pd.to_timedelta(p.h, unit="h")
        p["ae"] = (p.q50 - p.y).abs()
        y_issue = df.pm25.ffill().reindex(p.t).to_numpy()
        change = p.y.to_numpy() - y_issue
        flags = reg.reindex(p.valid).reset_index(drop=True)
        flags["post_outage"] = (delta_at_issue.reindex(p.t).to_numpy() == 0) & \
                               (df.pm25_observed.rolling(12).mean().reindex(p.t).to_numpy() < 0.6)
        flags["rapid_onset"] = change > 100
        flags["rapid_clearing"] = change < -100
        flags["extreme_gt250"] = p.y.to_numpy() > EXTREME_THRESHOLD
        flags["all"] = True
        bands = pd.cut(p.y, [0, 55, 125, 250, 2000], labels=["<55", "55-125", "125-250", ">250"])
        for h in sorted(p.h.unique()):
            sel = (p.h == h).to_numpy()
            for col in flags:
                f = flags[col].to_numpy(bool) & sel
                if f.sum() >= 20:
                    rows.append({"model": m, "h": h, "regime": col, "n": int(f.sum()),
                                 "MAE": float(p.ae.to_numpy()[f].mean()),
                                 "bias": float((p.q50 - p.y).to_numpy()[f].mean())})
            # timing lag
            g = p[sel].set_index("valid").sort_index()
            obs = df.pm25.reindex(g.index)
            best = max(range(0, h + 1), key=lambda L: g.q50.shift(-L).corr(obs) if L else g.q50.corr(obs))
            lag_rows.append({"model": m, "h": h, "lag_hours": best,
                             "corr_at_0": float(g.q50.corr(obs)),
                             "corr_at_lag": float(g.q50.shift(-best).corr(obs))})
            if "q05" in p:
                for b in bands.cat.categories:
                    f = (bands == b).to_numpy() & sel
                    if f.sum() >= 20:
                        cal_rows.append({"model": m, "h": h, "band": b, "n": int(f.sum()),
                                         "below_q05": float((p.y < p.q05).to_numpy()[f].mean()),
                                         "below_q50": float((p.y < p.q50).to_numpy()[f].mean()),
                                         "above_q95": float((p.y > p.q95).to_numpy()[f].mean())})
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / f"error_regimes_{split}{suffix}.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(RESULTS / f"error_lag_{split}{suffix}.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(RESULTS / f"error_calibration_{split}{suffix}.csv", index=False)
    return R, pd.DataFrame(lag_rows), pd.DataFrame(cal_rows), preds


def worst_days(pred, k=10):
    df = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    p = pred[pred.h == 24].copy()
    p["valid"] = p.t + pd.Timedelta(hours=24)
    p["day"] = p.valid.dt.tz_convert("Asia/Karachi").dt.date
    d = p.assign(ae=(p.q50 - p.y).abs(), err=p.q50 - p.y).groupby("day").agg(
        MAE=("ae", "mean"), bias=("err", "mean"), obs_mean=("y", "mean"), n=("y", "size"))
    d = d[d.n >= 12].sort_values("MAE", ascending=False).head(k)
    local_day = df.index.tz_convert("Asia/Karachi").date
    w = df.groupby(local_day)[["w_boundary_layer_height", "w_wind_speed_10m", "w_precipitation",
                               "w_relative_humidity_2m"]].mean()
    return d.join(w, how="left").round(1)


def plot_regimes(R, models, h=24, split="test", out_suffix=""):
    sub = R[(R.h == h) & R.model.isin(models)]
    order = ["all", "stagnation", "humid_night_fog", "rain_washout", "daytime_mixing", "fireworks_night",
             "post_outage", "rapid_onset", "rapid_clearing", "extreme_gt250"]
    order = [o for o in order if o in set(sub.regime)]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    wbar = 0.8 / len(models)
    colors = ["#9ca3af", "#f59e0b", "#6b7280", "#2563eb", "#111827", "#b45309", "#1f4e79"]
    for i, m in enumerate(models):
        g = sub[sub.model == m].set_index("regime").reindex(order)
        ax.bar(np.arange(len(order)) + i * wbar, g.MAE, wbar, label=m, color=colors[i % len(colors)])
    ax.set_xticks(np.arange(len(order)) + 0.4 - wbar / 2, [o.replace("_", "\n") for o in order], fontsize=7)
    season = {"test": "Test season 2024-25", "test2": "Season 2025-26 (network)"}.get(split, split)
    ax.set(ylabel="MAE (ug/m3)", title=f"{season}: error by regime, +{h} h")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    suffix = "" if split == "test" else f"_{split}"
    fig.savefig(FIG / f"error_regimes_h{h}{suffix}{out_suffix}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="persistence,lgbm,gru,smogcast")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default="", help="output-file suffix (keeps the main analysis files intact)")
    a = ap.parse_args()
    models = a.models.split(",")
    R, L, C, preds = analyse(models, a.split, a.suffix)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(R[R.h == 24].pivot_table(index="regime", columns="model", values="MAE").round(1))
        print(R[R.h == 24].pivot_table(index="regime", columns="model", values="n").iloc[:, 0])
        print(L.pivot_table(index="model", columns="h", values="lag_hours"))
        if len(C):
            print(C[C.h == 24].round(3).to_string(index=False))
        main_model = models[-1]
        if main_model in preds:
            wd = worst_days(preds[main_model])
            wd.to_csv(RESULTS / f"error_worst_days_{a.split}{a.suffix}.csv")
            print(wd)
    plot_regimes(R, [m for m in models if m in preds], split=a.split, out_suffix=a.suffix)


if __name__ == "__main__":
    main()
