"""Fill gaps in the live OBSERVATIONS after the hourly task was off, then re-score.

Only measured PM2.5 is fetched (same sensors and calibration as src/live.py), so forecasts that
were really issued before the outage can be scored. It never creates or back-dates a forecast,
and never changes an observation that is already stored.

python -m src.backfill_obs [days]
"""
import sys

import pandas as pd

from src.live import LIVE, live_pm, live_weather, score

if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    new = live_pm(live_weather(past_days=days + 1), hours=24 * days).rename_axis("time")
    path = LIVE / "observations.csv"
    old = pd.read_csv(path, parse_dates=["time"], index_col="time")
    before = len(score())
    merged = old.combine_first(new).sort_index()[old.columns]
    merged.to_csv(path)
    s = score()
    print(f"observations {len(old)} -> {len(merged)}, scored {before} -> {len(s)}")
