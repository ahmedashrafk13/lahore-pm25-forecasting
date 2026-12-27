"""Evaluation metrics. All point metrics are computed in ug/m3 (not log space)."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import EXTREME_THRESHOLD


def point_metrics(y, p):
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e)), "n": int(len(y))}


def extreme_metrics(y, p, thr=EXTREME_THRESHOLD):
    """Hazardous-hour detection from the point (median) forecast."""
    ev, pe = y > thr, p > thr
    tp, fn, fp = int((ev & pe).sum()), int((ev & ~pe).sum()), int((~ev & pe).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
    return {"ext_recall": rec, "ext_precision": prec, "ext_F1": f1, "ext_events": int(ev.sum()),
            "ext_MAE": float(np.mean(np.abs(p[ev] - y[ev]))) if ev.any() else np.nan}


def interval_metrics(y, lo, hi, nominal=0.90):
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    # Winkler / interval score (lower is better): width + penalty for misses
    a = 1 - nominal
    score = width + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
    return {"PICP": float(inside.mean()), "width": float(np.mean(width)),
            "interval_score": float(np.mean(score))}


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def diebold_mariano(e1, e2, h=1, loss=np.abs):
    """DM test (two-sided) with Newey-West variance (lag h-1) and Harvey small-sample correction.
    e1, e2: forecast errors aligned in time. Negative statistic => model 1 better."""
    d = loss(e1) - loss(e2)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def block_bootstrap_mae_ci(y, p, t, n_boot=1000, seed=0):
    """95% CI of MAE resampling whole days (keeps within-day autocorrelation)."""
    days = pd.to_datetime(t).floor("D")
    ae = pd.Series(np.abs(p - y)).groupby(np.asarray(days)).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ae), size=(n_boot, len(ae)))
    s, c = ae["sum"].to_numpy()[idx].sum(1), ae["count"].to_numpy()[idx].sum(1)
    b = s / c
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def evaluate_frame(df):
    """df columns: t, h, y, q50 (+ optional q05, q95). Returns one row per horizon."""
    rows = []
    for h, g in df.groupby("h"):
        g = g.dropna(subset=["y", "q50"])
        y, p = g.y.to_numpy(), g.q50.to_numpy()
        r = {"h": h, **point_metrics(y, p), **extreme_metrics(y, p)}
        lo, hi = block_bootstrap_mae_ci(y, p, g.t.to_numpy())
        r["MAE_lo"], r["MAE_hi"] = lo, hi
        if "q05" in g and g.q05.notna().all():
            r.update(interval_metrics(y, g.q05.to_numpy(), g.q95.to_numpy()))
            r["pinball_avg"] = np.mean([pinball(y, g[c].to_numpy(), tau)
                                        for c, tau in (("q05", .05), ("q50", .5), ("q95", .95))])
        rows.append(r)
    return pd.DataFrame(rows)
