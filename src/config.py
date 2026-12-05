"""Central configuration: paths, locations, sources and the frozen evaluation splits."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
for p in (RAW, PROCESSED, RESULTS):
    p.mkdir(parents=True, exist_ok=True)


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
OPENAQ_KEY = os.environ.get("OPENAQ_API_KEY", "")

# Lahore: US Consulate reference monitor (BAM-1020, StateAir), OpenAQ location 8664.
LAHORE = dict(name="Lahore", lat=31.5601, lon=74.3359)
REFERENCE_LOCATION = 8664
# Clarity low-cost node that overlaps both the consulate (2023-11 .. 2025-03) and the
# post-2025 AirGradient/Hawanama network: used as the calibration bridge.
BRIDGE_LOCATION = 1894641

# All timestamps are stored in UTC; Pakistan Standard Time is UTC+5 with no DST.
TZ_LOCAL = "Asia/Karachi"

# ---------------------------------------------------------------------------
# Frozen chronological splits (decided before any model was trained).
# A "season" runs Jul 1 -> Jun 30 so each one contains one full winter smog period.
# Train: everything up to 2023-06-30 (4 winters: 19-20, 20-21, 21-22, 22-23 + early 2019)
# Val:   2023-07-01 .. 2024-06-30 (winter 23-24) - model selection / early stopping only
# Test:  2024-07-01 .. 2025-03-04 (winter 24-25, incl. the record Nov-2024 episode) - touched once
# Test-2 (prospective, network data): 2025-07-01 .. 2026-06-30 (winter 25-26)
# Live:  forecasts issued from 2026-12 onward and scored as observations arrive.
# ---------------------------------------------------------------------------
SPLITS = {
    "train": ("2019-01-01", "2023-06-30 23:00"),
    "val": ("2023-07-01", "2024-06-30 23:00"),
    "test": ("2024-07-01", "2025-03-04 23:00"),
    "test2": ("2025-07-01", "2026-06-30 23:00"),
}

HORIZONS = [6, 12, 24]          # hours ahead
LOOKBACK = 72                   # hours of history fed to sequence models
EXTREME_THRESHOLD = 250.0       # ug/m3; inside the US EPA "hazardous" band (> 225.4, 2024 breakpoints)
QUANTILES = [0.05, 0.5, 0.95]   # 90% prediction interval + median

# Fire source regions for the crop-residue-burning transport feature (lat/lon boxes).
FIRE_REGIONS = {
    # Indian Punjab + Haryana (largest paddy-stubble burning region, mostly SE/E of Lahore)
    "india_punjab_haryana": dict(lat=(28.5, 32.5), lon=(74.0, 77.5)),
    # Pakistani Punjab around Lahore (Sheikhupura, Kasur, Okara, Gujranwala ...)
    "pak_punjab": dict(lat=(29.5, 33.0), lon=(71.5, 74.6)),
}

# Upwind regulatory monitors in Indian Punjab (CPCB/PPCB, via OpenAQ; hourly since 2018 and live).
# In the smog season the low-level flow over the Indo-Gangetic plain is mostly easterly, so these
# stations see the regional plume before (or while) it reaches Lahore. Values are lagged by
# UPWIND_LAG_H hours so that a reading is only used once it would have been published.
UPWIND_STATIONS = {"amritsar": 5551, "jalandhar": 5542, "ludhiana": 5569, "patiala": 5544,
                   "bathinda": 6939}
UPWIND_LAG_H = 2
