"""Local observation record from published Lahore airport reports (the team does not live in Lahore).

Uses the latest OPLA report in every hour since 1 Dec 2026 (no hand selection). For each hour it adds the calibrated
network PM2.5 and the most recent SmogCast forecast issued at least 6 h earlier. These are the
airport's observations, never presented as the team's; data/local_log/observation_log.csv is separate.

Run after src.fetch_metar:  python -m src.airport_log
"""
import json

import pandas as pd

from src.config import RESULTS, ROOT
from src.visibility_check import METAR, SEASON_START, weather_class

LIVE = ROOT / "data" / "live"
OUT = ROOT / "data" / "local_log" / "airport_observations.csv"
MIN_LEAD = 6
# same visibility limits as docs/OBSERVATION_LOG.md
CATS = [("severe", 0, .2), ("smog or fog", .2, 1), ("hazy", 1, 5), ("clear", 5, 1e9)]


def main():
    m = pd.read_parquet(METAR)
    m = m[m.vis_km.notna() & (m.valid >= SEASON_START.tz_convert("UTC"))].copy()
    m["time"] = m.valid.dt.floor("h")
    m = m.sort_values("valid").groupby("time", as_index=False).last()
    m["weather"] = m.wxcodes.map(weather_class)
    v = m.vis_km.round(1)
    m["category"] = ""
    for name, lo, hi in CATS:
        m.loc[(v >= lo) & (v < hi), "category"] = name
    obs = pd.read_csv(LIVE / "observations.csv", parse_dates=["time"]).set_index("time")["pm25"]
    m["measured_pm25"] = m.time.map(obs).round(1)
    f = pd.read_csv(LIVE / "forecast_log.csv", parse_dates=["issued", "valid"])
    f = f[f.model.astype(str).str.startswith("smogcast") & (f.lead >= MIN_LEAD)]
    f = f.sort_values("issued").drop_duplicates("valid", keep="last").set_index("valid")
    m["forecast_issued"] = m.time.map(f.issued)
    m["forecast_pm25"] = m.time.map(f.q50).round(1)
    m["time_pkt"] = m.valid.dt.tz_convert("Asia/Karachi").dt.strftime("%Y-%m-%d %H:%M")
    m["source"] = "OPLA METAR (Iowa Environmental Mesonet)"
    m["vis_km"] = v
    m[["time_pkt", "vis_km", "category", "weather", "measured_pm25", "forecast_issued", "forecast_pm25",
       "source", "metar"]].to_csv(OUT, index=False)

    def med(s):
        return None if s.notna().sum() == 0 else round(float(s.median()))
    rows = []
    for name, *_ in CATS:
        g = m[m.category == name]
        p = g[g.measured_pm25.notna() & g.forecast_pm25.notna()]
        rows.append({"category": name, "reports": len(g), "n_measured": int(g.measured_pm25.notna().sum()),
                     "median_measured": med(g.measured_pm25), "n_forecast": len(p),
                     "median_forecast": med(p.forecast_pm25), "median_measured_same_hours": med(p.measured_pm25)})
    k = m[m.forecast_pm25.notna()]
    summ = {"reports": len(m), "days": int(m.time_pkt.str[:10].nunique()),
            "first": m.time_pkt.min(), "last": m.time_pkt.max(), "by_category": rows, "n_forecast": len(k),
            "spearman_vis_vs_measured": round(float(m.vis_km.corr(m.measured_pm25, method="spearman")), 2),
            "spearman_vis_vs_forecast": round(float(k.vis_km.corr(k.forecast_pm25, method="spearman")), 2)}
    (RESULTS / "airport_log_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
