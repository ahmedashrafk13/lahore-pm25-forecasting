"""Lahore airport (OPLA, Allama Iqbal International) routine weather reports (METAR), 2019 -> now.

Source: Iowa Environmental Mesonet (IEM) ASOS/METAR archive, public, no key.
Each report gives prevailing visibility and present-weather codes (FU smoke, HZ haze, BR mist,
FG fog, RA rain, ...), observed by airport meteorologists. They are an independent, objective
companion to the team's observation log and a check on the PM2.5 calibration.

Output: data/raw/weather/metar_opla.parquet  (valid UTC, vis_km, wxcodes, metar)
Run: python -m src.fetch_metar
"""
import io

import pandas as pd
import requests

from src.config import RAW

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OUT = RAW / "weather" / "metar_opla.parquet"
HEADERS = {"User-Agent": "academic-air-quality-research-client"}


CACHE = RAW / "metar_cache"


def month(a, b):
    """One calendar month [a, b). Months that are fully in the past are cached on disk, so a rerun
    near the deadline only re-downloads the current month (yearly requests were too slow)."""
    cache = CACHE / f"OPLA_{a:%Y%m}.csv"
    if cache.exists() and b <= pd.Timestamp.now("UTC").floor("D") - pd.Timedelta(days=2):
        return pd.read_csv(cache, na_values=["M"])
    params = {"station": "OPLA", "data": ["vsby", "wxcodes", "metar"], "tz": "Etc/UTC",
              "format": "onlycomma", "latlon": "no", "missing": "M", "trace": "T", "direct": "no",
              "report_type": "3", "year1": a.year, "month1": a.month, "day1": a.day,
              "year2": b.year, "month2": b.month, "day2": b.day}
    for _ in range(4):
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(r.text, encoding="utf-8")
            return pd.read_csv(io.StringIO(r.text), na_values=["M"])
        except requests.RequestException:
            continue
    raise RuntimeError(f"METAR download failed for {a:%Y-%m}")


def main():
    end = pd.Timestamp.now("UTC").floor("D") + pd.Timedelta(days=1)
    starts = pd.date_range(pd.Timestamp("2019-01-01", tz="UTC"), end, freq="MS")
    frames = []
    for a in starts:
        b = min(a + pd.offsets.MonthBegin(1), end)
        frames.append(month(a, b))
        print(f"  {a:%Y-%m}: {len(frames[-1])} reports", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    df["vis_km"] = pd.to_numeric(df["vsby"], errors="coerce") * 1.609344
    df["wxcodes"] = df["wxcodes"].fillna("")
    df = df.drop_duplicates("valid").sort_values("valid")[["valid", "vis_km", "wxcodes", "metar"]]
    df.to_parquet(OUT, index=False)
    print(f"METAR OPLA: {len(df):,} reports {df.valid.min()} .. {df.valid.max()}, "
          f"visibility missing {df.vis_km.isna().mean():.1%}")


if __name__ == "__main__":
    main()
