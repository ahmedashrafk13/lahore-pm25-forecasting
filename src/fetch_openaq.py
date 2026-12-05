"""Download raw hourly measurements from the public OpenAQ S3 archive (no key needed)
and station metadata from the OpenAQ v3 API (key from .env).

Usage:
    python -m src.fetch_openaq reference          # consulate + bridge sensor
    python -m src.fetch_openaq network            # Lahore low-cost network (AirGradient/Hawanama)
    python -m src.fetch_openaq cities             # other Pakistani consulate monitors
"""
import gzip
import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from src.config import RAW, OPENAQ_KEY, LAHORE, REFERENCE_LOCATION, BRIDGE_LOCATION

S3 = "https://openaq-data-archive.s3.amazonaws.com"
API = "https://api.openaq.org/v3"
OUT = RAW / "openaq"
OUT.mkdir(parents=True, exist_ok=True)
session = requests.Session()


def api(path, **params):
    r = session.get(f"{API}{path}", params=params, headers={"X-API-Key": OPENAQ_KEY}, timeout=60)
    r.raise_for_status()
    return r.json()


def list_keys(location_id):
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"records/csv.gz/locationid={location_id}/"}
        if token:
            params["continuation-token"] = token
        r = session.get(S3, params=params, timeout=60)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+)</Key>", r.text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
        if not m:
            return keys
        token = m.group(1)


def _get(key):
    for _ in range(4):
        try:
            r = session.get(f"{S3}/{key}", timeout=60)
            r.raise_for_status()
            return pd.read_csv(io.BytesIO(gzip.decompress(r.content)))
        except Exception:  # noqa: BLE001 - retry transient network errors
            continue
    print("  failed:", key)
    return None


def download_location(location_id, workers=32):
    out = OUT / f"loc_{location_id}.parquet"
    if out.exists():
        print(f"loc {location_id}: cached")
        return pd.read_parquet(out)
    keys = list_keys(location_id)
    with ThreadPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(_get, keys) if f is not None and len(f)]
    if not frames:
        print(f"loc {location_id}: no data")
        return None
    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.drop_duplicates(["sensors_id", "datetime", "parameter"]).sort_values("datetime")
    df.to_parquet(out, index=False)
    print(f"loc {location_id}: {len(keys)} files, {len(df)} rows, "
          f"{df.datetime.min()} .. {df.datetime.max()}, params={sorted(df.parameter.unique())}")
    return df


def nearby_locations(lat, lon, radius_m=25000):
    res, page = [], 1
    while True:
        d = api("/locations", coordinates=f"{lat},{lon}", radius=radius_m, limit=1000,
                page=page, parameters_id=2)
        res += d["results"]
        if len(d["results"]) < 1000:
            return res
        page += 1


def save_meta(name, locs):
    rows = [dict(id=r["id"], name=r["name"], provider=(r.get("provider") or {}).get("name"),
                 is_monitor=r.get("isMonitor"), lat=r["coordinates"]["latitude"],
                 lon=r["coordinates"]["longitude"],
                 first=(r.get("datetimeFirst") or {}).get("utc"),
                 last=(r.get("datetimeLast") or {}).get("utc"),
                 sensors=[s["parameter"]["name"] for s in r.get("sensors", [])]) for r in locs]
    pd.DataFrame(rows).to_csv(OUT / f"meta_{name}.csv", index=False)
    (OUT / f"meta_{name}.json").write_text(json.dumps(locs, indent=1))
    return pd.DataFrame(rows)


def main(what):
    if what == "reference":
        for loc in (REFERENCE_LOCATION, BRIDGE_LOCATION):
            download_location(loc)
    elif what == "network":
        meta = save_meta("lahore", nearby_locations(LAHORE["lat"], LAHORE["lon"]))
        meta = meta[meta["first"].notna() & meta["last"].notna()]
        span = pd.to_datetime(meta["last"]) - pd.to_datetime(meta["first"])
        meta = meta[(span > pd.Timedelta(days=30)) & ~meta["id"].isin([REFERENCE_LOCATION, BRIDGE_LOCATION])]
        print(f"{len(meta)} network locations with >30 days of data")
        for loc in meta["id"]:
            download_location(int(loc), workers=16)
    elif what == "cities":
        cities = {"Karachi": (24.84, 67.03), "Islamabad": (33.70, 73.06), "Peshawar": (34.01, 71.55)}
        rows = []
        for city, (la, lo) in cities.items():
            locs = [l for l in nearby_locations(la, lo, 25000) if l.get("isMonitor")]
            for l in locs:
                print(city, l["id"], l["name"], (l.get("datetimeFirst") or {}).get("utc"),
                      (l.get("datetimeLast") or {}).get("utc"))
                rows.append(l)
        save_meta("cities", rows)
        for l in rows:
            if "Diplomatic" in l["name"] or "StateAir" in str(l.get("provider")):
                download_location(l["id"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reference")
