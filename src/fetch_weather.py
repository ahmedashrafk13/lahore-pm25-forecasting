"""Meteorology and physics-model inputs from Open-Meteo (keyless), plus NASA FIRMS fire detections.

  era5      ERA5 reanalysis, hourly, 2019 -> now-5d        (past weather; "oracle" future weather)
  prevrun   Real forecasts issued ~24-48 h earlier          (honest future weather, 2022 ->)
  cams      CAMS global PM2.5 forecast                      (physics-model baseline, 2022-09 ->)
  fires     FIRMS VIIRS-SNPP active fires, Pakistan+India   (crop-residue burning signal)

Usage: python -m src.fetch_weather [era5|prevrun|cams|fires|all]
"""
import io
import sys
import time

import pandas as pd
import requests

from src.config import RAW, LAHORE, FIRE_REGIONS

OUT = RAW / "weather"
OUT.mkdir(parents=True, exist_ok=True)
VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
        "precipitation", "wind_speed_10m", "wind_direction_10m", "boundary_layer_height",
        "shortwave_radiation", "cloud_cover"]
END = pd.Timestamp.now('UTC').normalize().tz_localize(None)


def _om(url, start, end, hourly, extra=None, lat=None, lon=None):
    params = dict(latitude=lat or LAHORE["lat"], longitude=lon or LAHORE["lon"], start_date=start,
                  end_date=end, hourly=",".join(hourly), timezone="GMT", **(extra or {}))
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 429:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df.set_index("time")
    raise RuntimeError(r.text)


def yearly(url, first, last, hourly, name, lat=None, lon=None, **extra):
    frames = []
    for y in range(pd.Timestamp(first).year, pd.Timestamp(last).year + 1):
        s = max(pd.Timestamp(first), pd.Timestamp(f"{y}-01-01"))
        e = min(pd.Timestamp(last), pd.Timestamp(f"{y}-12-31"))
        frames.append(_om(url, s.date(), e.date(), hourly, extra, lat, lon))
        print(f"  {name} {y}: {len(frames[-1])} h")
    df = pd.concat(frames)
    df = df[~df.index.duplicated()]
    df.to_parquet(OUT / f"{name}.parquet")
    print(f"{name}: {len(df)} rows, null share:\n{df.isna().mean().round(3).to_string()}")
    return df


def era5():
    return yearly("https://archive-api.open-meteo.com/v1/archive", "2019-01-01",
                  END - pd.Timedelta(days=6), VARS, "era5")


def prevrun():
    hv = [f"{v}_previous_day1" for v in VARS]
    return yearly("https://previous-runs-api.open-meteo.com/v1/forecast", "2022-01-01",
                  END + pd.Timedelta(days=2), hv, "prevrun_day1")


def cams():
    return yearly("https://air-quality-api.open-meteo.com/v1/air-quality", "2022-08-01",
                  END + pd.Timedelta(days=3), ["pm2_5", "pm10", "dust", "carbon_monoxide"], "cams")


def fires():
    frames = []
    from concurrent.futures import ThreadPoolExecutor
    cache = RAW / "firms"
    cache.mkdir(exist_ok=True)

    def one(job):
        y, country = job
        out = cache / f"{y}_{country}.parquet"
        if out.exists():
            return pd.read_parquet(out)
        url = (f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/"
               f"viirs-snpp_{y}_{country}.csv")
        r = None
        for attempt in range(4):   # NASA's static file server is slow; retry timeouts
            try:
                r = requests.get(url, timeout=(30, 600))
                break
            except requests.RequestException as e:
                print(f"  fires {y} {country}: attempt {attempt + 1} failed ({type(e).__name__})", flush=True)
        if r is None or r.status_code != 200 or not r.text.startswith("latitude"):
            print(f"  fires {y} {country}: not available ({getattr(r, 'status_code', 'timeout')})", flush=True)
            return None
        df = pd.read_csv(io.StringIO(r.text))
        box = pd.Series(False, index=df.index)
        for reg in FIRE_REGIONS.values():
            box |= df.latitude.between(*reg["lat"]) & df.longitude.between(*reg["lon"])
        df = df[box]
        df.to_parquet(out)
        print(f"  fires {y} {country}: {len(df)} detections in source boxes", flush=True)
        return df

    jobs = [(y, c) for y in range(2019, END.year + 1) for c in ("Pakistan", "India")]
    with ThreadPoolExecutor(4) as ex:
        frames = [f for f in ex.map(one, jobs) if f is not None]
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df.acq_date + " " + df.acq_time.astype(str).str.zfill(4),
                                format="%Y-%m-%d %H%M", utc=True)
    df[["time", "latitude", "longitude", "frp", "confidence", "daynight", "type"]].to_parquet(
        OUT / "firms_viirs.parquet")
    print(f"fires: {len(df)} detections {df.time.min()} .. {df.time.max()}")
    return df


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in dict(era5=era5, prevrun=prevrun, cams=cams, fires=fires).items():
        if what in (name, "all"):
            fn()
