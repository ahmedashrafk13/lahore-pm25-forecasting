"""Non-neural baselines evaluated on exactly the same issue times / targets as the neural models.

  persistence        y(t+h) = last observed y at or before t
  diurnal            y(t+h) = last observed y at or before t+h-24 (same hour yesterday)
  climatology        train-set mean of log PM2.5 by (month, local hour)
  lightgbm           gradient-boosted trees, one model per (horizon, quantile)
  cams_raw           CAMS global physics forecast at t+h
  cams_mos           CAMS with linear model-output-statistics correction fitted on VAL only

Run: python -m src.baselines [--variant issued|oracle|noisy]
Predictions -> results/preds/<name>__<split>.parquet  (t, h, y, q05, q50, q95 in ug/m3)
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import RESULTS, QUANTILES, PROCESSED
from src.features import build_problem, CAL, WEATHER, FUT_WEATHER, fire_cols

PRED = RESULTS / "preds"
PRED.mkdir(parents=True, exist_ok=True)
EVAL_H = [6, 12, 24]


def frame(prob, t, h, q50, q05=None, q95=None):
    y = np.expm1(prob.y[t + h])
    d = pd.DataFrame({"t": prob.df.index[t], "h": h, "y": y, "q50": q50})
    if q05 is not None:
        d["q05"], d["q95"] = q05, q95
    return d[np.isfinite(d.y)]


def locf(prob):
    return np.expm1(pd.Series(prob.y).ffill().to_numpy())


def persistence(prob, t):
    v = locf(prob)
    return pd.concat([frame(prob, t, h, v[t]) for h in EVAL_H])


def diurnal(prob, t):
    v = locf(prob)
    return pd.concat([frame(prob, t, h, v[t + h - 24]) for h in EVAL_H])


def _clim_key(df):
    local = df.index.tz_convert("Asia/Karachi")
    return pd.Series(list(zip(local.month, local.hour)), index=df.index)


def climatology(prob, t, train_prob=None):
    tp = train_prob or prob
    tkey = _clim_key(tp.df)
    tr = tp.df.split == "train"
    ylog = pd.Series(tp.y, index=tp.df.index)
    mean = ylog[tr].groupby(tkey[tr]).mean()
    q05 = ylog[tr].groupby(tkey[tr]).quantile(.05)
    q95 = ylog[tr].groupby(tkey[tr]).quantile(.95)
    key = _clim_key(prob.df)
    out = []
    for h in EVAL_H:
        k = key.iloc[t + h].to_numpy()
        out.append(frame(prob, t, h, np.expm1(mean.reindex(k).to_numpy()),
                         np.expm1(q05.reindex(k).to_numpy()), np.expm1(q95.reindex(k).to_numpy())))
    return pd.concat(out)


# --------------------------------------------------------------------------- LightGBM
def tabular(prob, t, h, variant):
    P = pd.DataFrame(prob.past, columns=prob.past_cols)
    pm = P["pm_log"].to_numpy()
    feats = {}
    for lag in (0, 1, 2, 3, 6, 12, 23, 47, 71):
        feats[f"pm_lag{lag}"] = pm[t - lag]
    s = pd.Series(pm)
    for w in (6, 24, 72):
        feats[f"pm_mean{w}"] = s.rolling(w).mean().to_numpy()[t]
    feats["pm_std24"] = s.rolling(24).std().to_numpy()[t]
    for c in prob.past_cols:
        if c != "pm_log" and not c.startswith("cal_"):
            feats[f"now_{c}"] = P[c].to_numpy()[t]
    fut = prob.fut.get(variant, prob.fut["oracle"])
    for j, c in enumerate(prob.fut_cols):
        feats[f"fut_{c}"] = fut[t + h, j]
        if c in FUT_WEATHER:   # mean of forecast over the window up to t+h
            feats[f"futmean_{c}"] = np.stack([fut[t + k, j] for k in range(1, h + 1)]).mean(0)
    return pd.DataFrame(feats)


def lightgbm(prob, t_tr, t_va, targets, variant_train, seed=0, extra_train=(), finetune=False):
    """Train per (horizon, quantile) on `prob` and predict every (problem, issue_times, variant)
    in `targets`. Returns one frame per target. `extra_train` = [(problem, issue_times), ...] are
    pooled into the training set (regional sites; early stopping stays on Lahore val).
    finetune=True is the tree analogue of pretrain -> fine-tune: boost on the regional sites only,
    then continue boosting from that model on Lahore train (both stages stop early on Lahore val)."""
    outs = [[] for _ in targets]
    for h in EVAL_H:
        ytr, yva = prob.y[t_tr + h], prob.y[t_va + h]
        mtr, mva = np.isfinite(ytr), np.isfinite(yva)
        Xtr = tabular(prob, t_tr, h, variant_train)[mtr]
        ytr = ytr[mtr]
        X_lh, y_lh = Xtr, ytr
        if extra_train:
            xs, ys = ([], []) if finetune else ([Xtr], [ytr])
            for p, t in extra_train:
                yy = p.y[t + h]
                mm = np.isfinite(yy)
                xs.append(tabular(p, t, h, variant_train)[mm])
                ys.append(yy[mm])
            Xtr, ytr = pd.concat(xs, ignore_index=True), np.concatenate(ys)
            mtr = np.ones(len(ytr), bool)
        Xva = tabular(prob, t_va, h, variant_train)[mva]
        Xte = [tabular(p, t, h, v) for p, t, v in targets]
        preds = [{} for _ in targets]
        for q in QUANTILES:
            def new():
                return lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=3000, learning_rate=0.03,
                                         num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
            m = new()
            m.fit(Xtr, ytr, eval_set=[(Xva, yva[mva])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            if finetune and extra_train:
                m2 = new()
                m2.fit(X_lh, y_lh, eval_set=[(Xva, yva[mva])], init_model=m.booster_,
                       callbacks=[lgb.early_stopping(100, verbose=False)])
                m = m2
            for i, X in enumerate(Xte):
                preds[i][q] = np.expm1(m.predict(X))
        for i, (p, t, _) in enumerate(targets):
            q05, q50, q95 = np.sort(np.stack([preds[i][q] for q in QUANTILES]), axis=0)  # no crossing
            outs[i].append(frame(p, t, h, q50, q05, q95))
    return [pd.concat(o) for o in outs]


# --------------------------------------------------------------------------- CAMS
def cams(prob, t, t_fit=None, fit_prob=None):
    c = prob.df["cams_pm25"].to_numpy()
    raw = pd.concat([frame(prob, t, h, c[t + h]) for h in EVAL_H])
    raw = raw[np.isfinite(raw.q50)]
    if t_fit is None:
        return raw, None
    fp = fit_prob or prob
    cfit = fp.df["cams_pm25"].to_numpy()
    mos = []
    for h in EVAL_H:   # log-linear MOS: log y = a + b log cams, fitted on validation only
        yf, cf = fp.y[t_fit + h], np.log1p(cfit[t_fit + h])
        m = np.isfinite(yf) & np.isfinite(cf)
        b, a = np.polyfit(cf[m], yf[m], 1)
        resid = yf[m] - (a + b * cf[m])
        lo, hi = np.quantile(resid, [.05, .95])
        z = a + b * np.log1p(c[t + h])
        mos.append(frame(prob, t, h, np.expm1(z), np.expm1(z + lo), np.expm1(z + hi)))
    mos = pd.concat(mos)
    return raw, mos[np.isfinite(mos.q50)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--fire", action="store_true", help="A4: LightGBM with fire inputs")
    ap.add_argument("--upwind", action="store_true", help="A8: LightGBM with upwind monitors")
    ap.add_argument("--pooled", type=int, default=0,
                    help="LightGBM trained on Lahore + the N nearest regional sites (-1 = all): the fair "
                         "tree-model counterpart of regional pretraining")
    ap.add_argument("--pooled-ft", action="store_true",
                    help="with --pooled: boost on the regional sites, then continue boosting on Lahore")
    args = ap.parse_args()
    extra = args.fire or args.upwind or args.pooled
    suffix = ("_fire" if args.fire else "") + ("_upwind" if args.upwind else "")
    ap_ft = args.pooled_ft
    if args.pooled:
        suffix += "_pooled" if args.pooled < 0 else f"_pooled{args.pooled}"
        suffix += "_ft" if ap_ft else ""
    prob = build_problem(use_fire=args.fire, use_upwind=args.upwind)
    t_tr, t_va = prob.issue_times("train"), prob.issue_times("val")
    targets = [(prob, prob.issue_times(s), s) for s in args.splits.split(",")]
    net = PROCESSED / "lahore_network_hourly.parquet"
    if net.exists():   # prospective season on the calibrated network (frozen models)
        p2 = build_problem(table="lahore_network_hourly", stats_from=prob, use_fire=args.fire,
                           use_upwind=args.upwind)
        targets.append((p2, p2.issue_times("test2"), "test2"))
    for p, t, split in ([] if extra else targets):
        print(f"{split}: {len(t)} issue times")
        persistence(p, t).to_parquet(PRED / f"persistence__{split}.parquet")
        diurnal(p, t).to_parquet(PRED / f"diurnal__{split}.parquet")
        climatology(p, t, prob).to_parquet(PRED / f"climatology__{split}.parquet")
        raw, mos = cams(p, t, t_va if split != "val" else None, prob)
        raw.to_parquet(PRED / f"cams_raw__{split}.parquet")
        if mos is not None:
            mos.to_parquet(PRED / f"cams_mos__{split}.parquet")
    # LightGBM: trained on train (+ early stopping on val).
    runs = {"lgbm_oracle": ("oracle", "oracle")}            # upper bound: future ERA5
    if "issued" in prob.fut:
        runs["lgbm"] = ("noisy", "issued")                  # honest: matched-noise train, issued test
        runs["lgbm_cleantrain"] = ("oracle", "issued")      # mismatch control
    if extra:   # feature ablation: only the honest LightGBM, renamed
        runs = {f"lgbm{suffix}": ("noisy", "issued")}
    extra_train = ()
    if args.pooled:
        from types import SimpleNamespace
        from src.train import load_sources
        src = load_sources(args.pooled, prob, SimpleNamespace(no_weather=False, no_mask=False))
        # exactly the regional hours the neural models train on (the sites' last pre-cutoff year is
        # held out there for pretraining early stopping, so it is left out here as well)
        extra_train = [(p, p.issue_times("train")) for p in src]
        print(f"pooled LightGBM: {len(src)} regional sites, "
              f"{sum(len(t) for _, t in extra_train)} extra issue times")
    for name, (vtr, vte) in runs.items():
        frames = lightgbm(prob, t_tr, t_va, [(p, t, vte) for p, t, _ in targets], vtr,
                          extra_train=extra_train, finetune=args.pooled_ft)
        for (_, _, split), fr in zip(targets, frames):
            fr.to_parquet(PRED / f"{name}__{split}.parquet")
        print(f"  {name} done")


if __name__ == "__main__":
    main()
