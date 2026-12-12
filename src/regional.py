"""Regional pretraining data: reference PM2.5 monitors across the Indo-Gangetic Plain (IGP).

Motivation (failure analysis, Part II): Lahore's training period holds only two complete
Novembers, so the model has seen very few smog *onsets*. The IGP shares Lahore's winter
meteorology (shallow boundary layer, calm north-westerly/easterly flow, crop-residue burning),
and its regulatory monitors hold many more winters. We pretrain on them and fine-tune on Lahore.

Leakage rules (frozen before any regional model was trained):
  * every source-site hour is cut at the END of Lahore's training period (2023-06-30 23:00 UTC),
    so no source data overlaps Lahore's validation or test seasons;
  * Islamabad / Peshawar / Karachi (the cross-city zero-shot sites) and Lahore's own monitors are
    excluded, so the cross-city experiment stays zero-shot;
  * source sites use the same QC as the Lahore reference (src.build_dataset.qc_reference).

Run:  python -m src.regional discover     # candidate monitors + winter-coverage screen (S3 listing)
      python -m src.regional select       # re-apply the selection rule to the cached screen
      python -m src.regional download     # PM2.5 for the selected sites (S3, years <= 2023)
      python -m src.regional weather      # ERA5 per site (Open-Meteo archive)
      python -m src.regional build        # one hourly table per site, same columns as Lahore
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.config import RAW, PROCESSED, RESULTS, SPLITS, REFERENCE_LOCATION, BRIDGE_LOCATION
from src import fetch_openaq as oaq

OUT = RAW / "openaq" / "regional"
OUT.mkdir(parents=True, exist_ok=True)
META = RESULTS / "regional_sites.json"

BBOX = "66.0,20.0,92.5,34.5"            # Pakistan Punjab/KP .. Bangladesh, Rajasthan .. Himalaya foothills
FIRST_YEAR, CUTOFF = 2016, pd.Timestamp(SPLITS["train"][1], tz="UTC")
EXCLUDE = {REFERENCE_LOCATION, BRIDGE_LOCATION, 8634, 8088, 8156}   # Lahore + cross-city sites
REFERENCE_PROVIDERS = ("CPCB", "caaqm", "AirNow", "StateAir")      # regulatory / BAM monitors only
MIN_WINTER_DAYS = 240                   # >= 2 winters of Oct-Jan daily files before the cutoff
DEDUP_DEG = 0.05                        # monitors closer than ~5 km are treated as one site
MAX_PER_CITY = 4                        # cap metro clusters (Delhi has ~40 monitors)
CITY_DEG = 0.6
MAX_KM = 800                            # same airshed: Punjab, Haryana, Delhi-NCR, western UP, N Rajasthan
MIN_LAT = 25.0


def _winter_days(keys):
    days = set()
    for k in keys:
        m = re.search(r"year=(\d{4})/month=(\d{2})/.*?(\d{8})\.csv", k)
        if not m:
            continue
        d = pd.Timestamp(m.group(3), tz="UTC")
        if d.month in (10, 11, 12, 1) and d <= CUTOFF:
            days.add(d)
    return len(days)


def discover():
    locs, page = [], 1
    while True:
        d = oaq.api("/locations", bbox=BBOX, parameters_id=2, limit=1000, page=page, monitor="true")
        locs += d["results"]
        if len(d["results"]) < 1000:
            break
        page += 1
    rows = []
    for r in locs:
        prov = (r.get("provider") or {}).get("name") or ""
        first = (r.get("datetimeFirst") or {}).get("utc")
        if r["id"] in EXCLUDE or not first or first > "2021-06-30":
            continue
        if not prov.startswith(REFERENCE_PROVIDERS):
            continue
        rows.append(dict(id=r["id"], name=r["name"], provider=prov,
                         lat=r["coordinates"]["latitude"], lon=r["coordinates"]["longitude"], first=first))
    print(f"{len(locs)} locations in bbox, {len(rows)} reference monitors starting before mid-2021")

    def screen(row):
        try:
            keys = oaq.list_keys(row["id"])
        except Exception as e:  # noqa: BLE001
            print("  list failed", row["id"], e)
            keys = []
        return {**row, "winter_days": _winter_days(keys)}

    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(screen, rows))
    pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False)
    select()


def km_from_lahore(lat, lon):
    from src.config import LAHORE
    p1, p2 = np.radians(LAHORE["lat"]), np.radians(lat)
    return 6371 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2)
                                    * np.cos(np.radians(lon - LAHORE["lon"])), -1, 1))


def select():
    df = pd.read_csv(OUT / "candidates.csv")
    df["km"] = km_from_lahore(df.lat, df.lon)
    df = df[(df.km <= MAX_KM) & (df.lat >= MIN_LAT)].sort_values("winter_days", ascending=False)
    # selection: coverage threshold -> de-duplicate co-located monitors -> cap metro clusters
    sel = []
    for r in df[df.winter_days >= MIN_WINTER_DAYS].itertuples():
        if any(abs(r.lat - s.lat) < DEDUP_DEG and abs(r.lon - s.lon) < DEDUP_DEG for s in sel):
            continue
        if sum(abs(r.lat - s.lat) < CITY_DEG and abs(r.lon - s.lon) < CITY_DEG for s in sel) >= MAX_PER_CITY:
            continue
        sel.append(r)
    sel = sorted(sel, key=lambda r: r.km)      # nearest first: the data-scaling ablation adds sites in this order
    out = [dict(id=int(s.id), name=s.name, provider=s.provider, lat=float(s.lat), lon=float(s.lon),
                km=round(float(s.km)), winter_days=int(s.winter_days)) for s in sel]
    META.write_text(json.dumps({"rule": dict(min_winter_days=MIN_WINTER_DAYS, dedup_deg=DEDUP_DEG,
                                             max_per_city=MAX_PER_CITY, city_deg=CITY_DEG,
                                             max_km=MAX_KM, min_lat=MIN_LAT,
                                             cutoff=str(CUTOFF), providers=REFERENCE_PROVIDERS,
                                             excluded=sorted(EXCLUDE)),
                                "sites": out}, indent=1))
    print(f"selected {len(out)} sites:")
    for s in out:
        print(f"  {s['id']:>7} {s['km']:>4} km {s['winter_days']:>4} winter days  {s['lat']:.2f},{s['lon']:.2f}  {s['name']}")


def sites():
    return json.loads(META.read_text())["sites"]


def download():
    def one(s):
        out = OUT / f"loc_{s['id']}.parquet"
        if out.exists():
            return
        keys = [k for k in oaq.list_keys(s["id"])
                if (m := re.search(r"year=(\d{4})", k)) and FIRST_YEAR <= int(m.group(1)) <= CUTOFF.year]
        with ThreadPoolExecutor(24) as ex:
            frames = [f for f in ex.map(oaq._get, keys) if f is not None and len(f)]
        if not frames:
            print(f"  {s['id']}: no data")
            return
        df = pd.concat(frames, ignore_index=True)
        df = df[df.parameter == "pm25"]
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df[df.datetime <= CUTOFF].drop_duplicates(["sensors_id", "datetime"]).sort_values("datetime")
        df[["datetime", "value", "sensors_id", "parameter"]].to_parquet(out, index=False)
        print(f"  {s['id']} {s['name'][:30]}: {len(keys)} files, {len(df)} rows", flush=True)

    for s in sites():
        one(s)


def _grid_key(s):
    # ERA5 is on a 0.25 deg grid: sites in the same cell share one download
    return f"{round(s['lat'] * 4) / 4:.2f}_{round(s['lon'] * 4) / 4:.2f}"


def weather():
    from src import fetch_weather as fw
    done = set()
    for s in sites():
        g = _grid_key(s)
        if g in done or (RAW / "weather" / f"era5_igp_{g}.parquet").exists():
            done.add(g)
            continue
        fw.yearly("https://archive-api.open-meteo.com/v1/archive", f"{FIRST_YEAR}-01-01",
                  CUTOFF.tz_localize(None).normalize(), fw.VARS, f"era5_igp_{g}", lat=s["lat"], lon=s["lon"])
        done.add(g)


def build():
    from src.build_dataset import qc_reference, calendar
    summary = []
    for s in sites():
        p = OUT / f"loc_{s['id']}.parquet"
        if not p.exists():
            continue
        raw = pd.read_parquet(p)
        ser = raw.set_index("datetime")["value"].astype(float).sort_index()
        ser.index = ser.index.floor("h")
        ser = ser.groupby(level=0).mean()
        pm, log = qc_reference(ser)
        index = pd.date_range(pd.Timestamp(f"{FIRST_YEAR}-01-01", tz="UTC"), CUTOFF, freq="h")
        df = pd.DataFrame(index=index)
        df.index.name = "time"
        df["pm25"] = pm.reindex(index)
        df["pm25_observed"] = df.pm25.notna().astype(float)
        era = pd.read_parquet(RAW / "weather" / f"era5_igp_{_grid_key(s)}.parquet").reindex(index)
        era.columns = [f"w_{c}" for c in era.columns]
        wd, ws = np.deg2rad(era.pop("w_wind_direction_10m")), era["w_wind_speed_10m"]
        era["w_u"], era["w_v"] = -ws * np.sin(wd), -ws * np.cos(wd)
        era["w_ventilation"] = era["w_boundary_layer_height"] * ws / 3.6
        df = df.join(era.interpolate(limit=3)).join(calendar(index))
        # every source hour is pretraining data; the last 12 months before the cutoff are held out
        # for pretraining early stopping (still strictly before Lahore's validation season)
        df["split"] = np.where(df.index < CUTOFF - pd.Timedelta(days=365), "train", "val")
        df.to_parquet(PROCESSED / f"igp_{s['id']}_hourly.parquet")
        w = df[df.index.month.isin([10, 11, 12, 1])]
        summary.append(dict(id=s["id"], name=s["name"], lat=s["lat"], lon=s["lon"],
                            valid_hours=int(df.pm25_observed.sum()),
                            winter_valid_hours=int(w.pm25_observed.sum()),
                            median=round(float(df.pm25.median()), 1),
                            hours_gt250=int((df.pm25 > 250).sum()),
                            qc_removed=log["removed_share"]))
        print(f"  {s['id']:>7} valid {summary[-1]['valid_hours']:>6} h, winter {summary[-1]['winter_valid_hours']:>6} h, "
              f"median {summary[-1]['median']:>6}, >250: {summary[-1]['hours_gt250']:>5}  {s['name'][:35]}")
    pd.DataFrame(summary).to_csv(RESULTS / "regional_sites_summary.csv", index=False)
    print(f"{len(summary)} site tables; total valid hours {sum(r['valid_hours'] for r in summary)}, "
          f">250: {sum(r['hours_gt250'] for r in summary)}")


if __name__ == "__main__":
    {"discover": discover, "select": select, "download": download, "weather": weather, "build": build}[sys.argv[1]]()
