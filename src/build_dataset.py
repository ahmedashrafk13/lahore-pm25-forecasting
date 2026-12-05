"""Clean, quality-control and synchronise all sources onto one hourly UTC grid.

Output: data/processed/lahore_hourly.parquet + results/data_audit.json
Every QC decision is counted so the datasheet can report exactly what was removed and why.

Run: python -m src.build_dataset
"""
import hashlib
import json

import numpy as np
import pandas as pd

from src.config import (RAW, PROCESSED, RESULTS, SPLITS, LAHORE, FIRE_REGIONS,
                        REFERENCE_LOCATION, EXTREME_THRESHOLD, UPWIND_STATIONS, UPWIND_LAG_H)
from src.events import event_frame

AUDIT = {}


# --------------------------------------------------------------------------- PM2.5 (target)
def load_pm(location_id, parameter="pm25"):
    df = pd.read_parquet(RAW / "openaq" / f"loc_{location_id}.parquet")
    df = df[df.parameter == parameter]
    s = df.set_index("datetime")["value"].astype(float).sort_index()
    s.index = s.index.floor("h")
    return s.groupby(level=0).mean()


def qc_reference(s: pd.Series) -> tuple[pd.Series, dict]:
    """QC rules for the BAM-1020 reference monitor. Returns cleaned series + counts."""
    n0 = int(s.notna().sum())
    log = {"raw_hours": n0}
    bad = s <= 0                                   # StateAir uses -999 / 0 for invalid
    log["nonpositive"] = int(bad.sum())
    s = s.mask(bad)
    hi = s > 1500                                  # above BAM-1020 plausible range
    log["above_1500"] = int(hi.sum())
    s = s.mask(hi)
    # stuck values: identical reading for >= 6 consecutive hours
    grp = (s != s.shift()).cumsum()
    run = s.groupby(grp).transform("size")
    stuck = (run >= 6) & s.notna()
    log["stuck_ge6h"] = int(stuck.sum())
    s = s.mask(stuck)
    # isolated single-hour spikes: >3x both neighbours and > 300 ug/m3 (instrument glitches)
    full = s.asfreq("h")
    prev, nxt = full.shift(1), full.shift(-1)
    spike = (full > 300) & (full > 3 * prev) & (full > 3 * nxt)
    log["isolated_spikes"] = int(spike.sum())
    full = full.mask(spike)
    log["clean_hours"] = int(full.notna().sum())
    log["removed_share"] = round(1 - log["clean_hours"] / n0, 4)
    return full, log


def gap_stats(s: pd.Series) -> dict:
    miss = s.isna().astype(int)
    runs = miss.groupby((miss != miss.shift()).cumsum()).agg(["first", "size"])
    gaps = runs[runs["first"] == 1]["size"]
    return {"n_gaps": int(len(gaps)), "gap_hours_total": int(gaps.sum()),
            "gap_len_p50": float(gaps.median()) if len(gaps) else 0,
            "gap_len_p95": float(gaps.quantile(0.95)) if len(gaps) else 0,
            "gap_len_max": int(gaps.max()) if len(gaps) else 0,
            "gaps_le_3h": int((gaps <= 3).sum()), "gaps_gt_24h": int((gaps > 24).sum())}


# --------------------------------------------------------------------------- weather
def load_weather(index):
    era = pd.read_parquet(RAW / "weather" / "era5.parquet").reindex(index)
    era.columns = [f"w_{c}" for c in era.columns]
    wd = np.deg2rad(era["w_wind_direction_10m"])
    ws = era["w_wind_speed_10m"]
    # meteorological convention: direction the wind blows FROM
    era["w_u"] = -ws * np.sin(wd)
    era["w_v"] = -ws * np.cos(wd)
    # ventilation coefficient (m^2/s): how well the boundary layer can dilute pollution
    era["w_ventilation"] = era["w_boundary_layer_height"] * ws / 3.6
    era = era.drop(columns=["w_wind_direction_10m"])
    AUDIT["weather_null_share"] = era.isna().mean().round(4).to_dict()
    return era.interpolate(limit=3)


# --------------------------------------------------------------------------- fires
def bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = map(np.deg2rad, (lat1, lat2, lon2 - lon1))
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.rad2deg(np.arctan2(x, y)) + 360) % 360


def fire_features(index, weather):
    """Upwind-weighted fire radiative power.

    For each source region R with centroid bearing b_R from Lahore, the hourly feature is
        F_R(t) = sum FRP of detections in R over (t-48h, t]  *  max(0, cos(theta_24h(t) - b_R))
    where theta_24h is the 24-h vector-mean wind direction (FROM) at Lahore. The cosine term is
    1 when air arrives from the region, 0 when it blows the other way. Only detections whose
    satellite overpass is <= t are used, so the feature is available at forecast issue time.
    """
    path = RAW / "weather" / "firms_viirs.parquet"
    if not path.exists():
        print("WARNING: FIRMS file missing - fire features skipped")
        return pd.DataFrame(index=index)
    f = pd.read_parquet(path)
    f = f[f.confidence.astype(str).str.lower() != "l"]   # drop low-confidence detections
    f = f[f["type"].fillna(0).astype(int) == 0]          # vegetation fires only (no static/industrial)
    out = pd.DataFrame(index=index)
    u24 = weather["w_u"].rolling(24, min_periods=12).mean()
    v24 = weather["w_v"].rolling(24, min_periods=12).mean()
    wind_from = (np.rad2deg(np.arctan2(-u24, -v24)) + 360) % 360
    AUDIT["fires"] = {}
    for name, reg in FIRE_REGIONS.items():
        m = f.latitude.between(*reg["lat"]) & f.longitude.between(*reg["lon"])
        g = f[m]
        hourly = g.set_index(g.time.dt.floor("h"))["frp"].groupby(level=0).sum()
        # FIRMS near-real-time products publish ~3 h after overpass: shift so a detection is only
        # "known" 3 h after acquisition (no look-ahead even in live operation).
        hourly = hourly.reindex(index, fill_value=0.0).shift(3, fill_value=0.0)
        frp48 = hourly.rolling(48, min_periods=1).sum()
        clat, clon = np.mean(reg["lat"]), np.mean(reg["lon"])
        b = bearing(LAHORE["lat"], LAHORE["lon"], clat, clon)
        align = np.cos(np.deg2rad(wind_from - b)).clip(lower=0).fillna(0)
        out[f"fire_frp48_{name}"] = np.log1p(frp48)
        out[f"fire_upwind_{name}"] = np.log1p(frp48 * align)
        AUDIT["fires"][name] = {"detections": int(m.sum()), "bearing_deg": round(float(b), 1)}
    return out


# --------------------------------------------------------------------------- upwind monitors
def upwind_features(index):
    """Log PM2.5 at the Indian Punjab monitors, lagged UPWIND_LAG_H h (publication latency).

    up_<station>  log1p PM2.5 (same QC as the target: drop <= 0, > 1500, stuck >= 6 h), LOCF <= 6 h
    up_med        median over the stations reporting at that hour
    up_frac       fraction of stations reporting (lets models discount a thin median)
    """
    out = pd.DataFrame(index=index)
    AUDIT["upwind"] = {}
    for name, loc in UPWIND_STATIONS.items():
        p = RAW / "openaq" / f"loc_{loc}.parquet"
        if not p.exists():
            print(f"WARNING: upwind station {name} ({loc}) missing")
            continue
        s, qc = qc_reference(load_pm(loc))
        s = s.reindex(index).shift(UPWIND_LAG_H)
        AUDIT["upwind"][name] = {"location_id": loc, "coverage": round(float(s.notna().mean()), 3),
                                 "qc": qc}
        out[f"up_{name}"] = np.log1p(s.ffill(limit=6))
    if out.shape[1]:
        cols = list(out.columns)
        out["up_med"] = out[cols].median(axis=1)
        out["up_frac"] = out[cols].notna().mean(axis=1)
    return out


# --------------------------------------------------------------------------- calendar
def calendar(index):
    local = index.tz_convert("Asia/Karachi")
    out = pd.DataFrame(index=index)
    out["cal_hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["cal_hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    doy = local.day_of_year
    out["cal_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["cal_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["cal_weekend"] = (local.day_of_week >= 5).astype(float)   # Sat/Sun
    return out


# --------------------------------------------------------------------------- main
def assign_split(index):
    split = pd.Series("none", index=index)
    for name, (a, b) in SPLITS.items():
        split[(index >= pd.Timestamp(a, tz="UTC")) & (index <= pd.Timestamp(b, tz="UTC"))] = name
    return split


def main():
    ref_raw = load_pm(REFERENCE_LOCATION)
    start = ref_raw.index.min().floor("D")
    end = pd.Timestamp(SPLITS["test"][1], tz="UTC")
    ref_raw = ref_raw[:end]
    ref, AUDIT["qc_reference"] = qc_reference(ref_raw)
    index = pd.date_range(start, end, freq="h", tz="UTC")
    df = pd.DataFrame(index=index)
    df.index.name = "time"
    df["pm25"] = ref.reindex(index)
    df["pm25_observed"] = df["pm25"].notna().astype(float)
    AUDIT["gaps"] = gap_stats(df["pm25"])

    w = load_weather(index)
    df = df.join(w).join(fire_features(index, w)).join(upwind_features(index)).join(calendar(index))
    df = df.join(event_frame(index))

    cams_path = RAW / "weather" / "cams.parquet"
    if cams_path.exists():
        cams = pd.read_parquet(cams_path).reindex(index)
        df["cams_pm25"] = cams["pm2_5"]

    df["split"] = assign_split(index)
    df.to_parquet(PROCESSED / "lahore_hourly.parquet")

    # ------------------------------------------------------------------ audit
    obs = df[df.pm25_observed == 1]
    AUDIT["span"] = [str(index.min()), str(index.max())]
    AUDIT["hours_total"] = len(df)
    AUDIT["coverage_by_split"] = {k: {"hours": int((df.split == k).sum()),
                                      "observed": int(((df.split == k) & (df.pm25_observed == 1)).sum()),
                                      "extreme_hours_gt250": int(((df.split == k) & (df.pm25 > EXTREME_THRESHOLD)).sum()),
                                      "mean": round(float(df.loc[df.split == k, "pm25"].mean()), 1)}
                                  for k in ["train", "val", "test"]}
    AUDIT["pm25_quantiles"] = obs.pm25.quantile([.05, .25, .5, .75, .95, .99, 1]).round(1).to_dict()
    monthly = df.pm25_observed.resample("MS").mean().round(3)
    AUDIT["monthly_coverage"] = {str(k.date()): v for k, v in monthly.items()}
    AUDIT["sha256_processed"] = hashlib.sha256(
        (PROCESSED / "lahore_hourly.parquet").read_bytes()).hexdigest()
    (RESULTS / "data_audit.json").write_text(json.dumps(AUDIT, indent=1, default=str))
    print(json.dumps({k: AUDIT[k] for k in ["qc_reference", "gaps", "coverage_by_split",
                                             "pm25_quantiles"]}, indent=1, default=str))


def build_network_table():
    """Same columns as the main table, but the target is the calibrated low-cost network series
    (2025-05 -> now). Used only for the prospective test-2 season and the live demo."""
    net = pd.read_parquet(PROCESSED / "network_hourly.parquet")
    era_end = pd.read_parquet(RAW / "weather" / "era5.parquet").index.max()
    index = pd.date_range(net.index.min().floor("D"), min(net.index.max(), era_end), freq="h", tz="UTC")
    df = pd.DataFrame(index=index)
    df.index.name = "time"
    df["pm25"] = net["pm25_network_ref"].reindex(index)
    df["pm25_observed"] = df["pm25"].notna().astype(float)
    w = load_weather(index)
    df = df.join(w).join(fire_features(index, w)).join(upwind_features(index)).join(calendar(index))
    df = df.join(event_frame(index))
    df["cams_pm25"] = pd.read_parquet(RAW / "weather" / "cams.parquet").reindex(index)["pm2_5"]
    df["split"] = assign_split(index)
    df.to_parquet(PROCESSED / "lahore_network_hourly.parquet")
    t2 = df[df.split == "test2"]
    print(f"network table: {len(df)} h, test2 observed {int(t2.pm25_observed.sum())} h, "
          f"hours > 250: {int((t2.pm25 > EXTREME_THRESHOLD).sum())}")


if __name__ == "__main__":
    main()
    if (PROCESSED / "network_hourly.parquet").exists():
        build_network_table()
