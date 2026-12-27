"""Build a reference-equivalent Lahore PM2.5 series for the period AFTER the US Consulate monitor
stopped (2025-03-04), from the city's low-cost sensor network (AirGradient + Hawanama).

Calibration chain (each link fitted on a real overlap period, checked on a later holdout):
  1. Clarity node 1894641  ->  consulate BAM-1020          overlap 2023-11 .. 2025-02
  2. network median        ->  calibrated Clarity           overlap 2025-05 .. 2026-08
  3. independent check     :   Hawanama "BAM, Civil Secretariat" (6135473), 2025-11/12 - a
                               regulatory-type BAM never used for fitting.
Model for every link (log space, humidity-aware because optical sensors over-/under-count
when particles absorb water):  log1p(ref) = a + b*log1p(x) + c*RH + d*RH^2 + e*T

Run: python -m src.network   -> data/processed/network_hourly.parquet, results/network_calibration.json
"""
import json

import numpy as np
import pandas as pd

from src.config import RAW, PROCESSED, RESULTS, REFERENCE_LOCATION, BRIDGE_LOCATION

INDEPENDENT_BAM = 6135473


def pm(loc, par="pm25"):
    p = RAW / "openaq" / f"loc_{loc}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d[d.parameter == par]
    if d.empty:
        return None
    s = d.set_index("datetime")["value"].astype(float)
    s.index = s.index.floor("h")
    return s.groupby(level=0).mean()


def qc(s):
    s = s.mask((s <= 0) | (s > 2000))
    grp = (s != s.shift()).cumsum()
    return s.mask(s.groupby(grp).transform("size") >= 6)


def design(x, met):
    rh = met["relative_humidity_2m"].reindex(x.index) / 100
    T = met["temperature_2m"].reindex(x.index) / 10
    return np.column_stack([np.ones(len(x)), np.log1p(x.to_numpy()), rh, rh ** 2, T])


def fit(x, y, met):
    X, t = design(x, met), np.log1p(y.to_numpy())
    ok = np.isfinite(X).all(1) & np.isfinite(t)
    beta, *_ = np.linalg.lstsq(X[ok], t[ok], rcond=None)
    return beta


def apply(beta, x, met):
    return pd.Series(np.expm1(design(x, met) @ beta), index=x.index)


def score(pred, y):
    j = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    e = j.p - j.y
    return {"n": len(j), "MAE": round(float(e.abs().mean()), 1), "bias": round(float(e.mean()), 1),
            "r": round(float(j.corr().iloc[0, 1]), 3)}


def main():
    met = pd.read_parquet(RAW / "weather" / "era5.parquet")
    # extend ERA5 (5-day latency) with issued forecasts for the most recent days
    prev = pd.read_parquet(RAW / "weather" / "prevrun_day1.parquet")
    prev.columns = [c.replace("_previous_day1", "") for c in prev.columns]
    met = met.combine_first(prev[["relative_humidity_2m", "temperature_2m"]])
    report = {}

    ref = qc(pm(REFERENCE_LOCATION))
    cl = qc(pm(BRIDGE_LOCATION))
    # ---- link 1: Clarity -> reference. Fit on first winter, check on second (chronological).
    j = pd.concat([cl.rename("x"), ref.rename("y")], axis=1).dropna()
    fit_p, chk_p = j[:"2024-06-30"], j["2024-07-01":]
    b1 = fit(fit_p.x, fit_p.y, met)
    report["link1_clarity_to_ref"] = {
        "fit_period": [str(fit_p.index.min()), str(fit_p.index.max())],
        "raw_holdout": score(chk_p.x, chk_p.y),
        "calibrated_holdout": score(apply(b1, chk_p.x, met), chk_p.y),
        "beta": b1.round(4).tolist()}
    b1 = fit(j.x, j.y, met)   # refit on all overlap for production use
    cl_cal = apply(b1, cl.dropna(), met)

    # ---- network median
    meta = pd.read_csv(RAW / "openaq" / "meta_lahore.csv")
    sensors = {}
    for loc in meta.id:
        if loc in (REFERENCE_LOCATION, BRIDGE_LOCATION, INDEPENDENT_BAM):
            continue
        s = pm(int(loc))
        if s is not None and s.notna().sum() > 24 * 30:
            sensors[int(loc)] = qc(s)
    net = pd.DataFrame(sensors).sort_index()
    med0 = net.median(axis=1)
    # drop sensors that disagree with the network (daily-mean correlation < 0.6)
    daily = net.resample("D").mean()
    md = med0.resample("D").mean()
    corr = daily.apply(lambda c: c.corr(md))
    keep = corr[corr >= 0.6].index
    net = net[keep]
    n_active = net.notna().sum(axis=1)
    med = net.median(axis=1).where(n_active >= 3)
    report["network"] = {"sensors_downloaded": len(sensors), "sensors_kept": int(len(keep)),
                         "dropped_low_corr": [int(c) for c in corr[corr < 0.6].index],
                         "median_active_sensors": float(n_active[n_active > 0].median()),
                         "span": [str(med.dropna().index.min()), str(med.dropna().index.max())]}

    # ---- link 2: network median -> calibrated Clarity. Fit on first 9 months, check on rest.
    j2 = pd.concat([med.rename("x"), cl_cal.rename("y")], axis=1).dropna()
    cut = j2.index.min() + pd.Timedelta(days=270)
    b2 = fit(j2[:cut].x, j2[:cut].y, met)
    report["link2_network_to_ref"] = {
        "overlap_hours": len(j2), "fit_until": str(cut),
        "raw_holdout": score(j2[cut:].x, j2[cut:].y),
        "calibrated_holdout": score(apply(b2, j2[cut:].x, met), j2[cut:].y)}
    b2 = fit(j2.x, j2.y, met)
    net_ref = apply(b2, med.dropna(), met).rename("pm25_network_ref")

    # ---- independent check against a BAM never used in fitting
    bam = pm(INDEPENDENT_BAM)
    if bam is not None:
        bam = qc(bam)
        report["independent_bam_check"] = {"raw_network_median": score(med, bam),
                                           "calibrated_network": score(net_ref, bam)}

    out = pd.DataFrame({"pm25_network_ref": net_ref, "network_median_raw": med,
                        "n_sensors": n_active}).dropna(subset=["network_median_raw"])
    out.index.name = "time"
    out.to_parquet(PROCESSED / "network_hourly.parquet")
    report["coefficients"] = {"link1": b1.round(4).tolist(), "link2": b2.round(4).tolist()}
    (RESULTS / "network_calibration.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
