"""Airport visibility check: an independent, objective record to set beside the PM2.5 data.

Lahore airport (OPLA) issues a routine weather report every 30-60 min with the prevailing visibility
and present-weather codes (FU smoke, HZ haze, BR mist, FG fog, RA rain ...). None of it is used by
any model, so it can check the data without leaking into training.

Three outputs:
  1. Median PM2.5 by reported weather (smoke / haze / mist / fog / rain / none), 2019 -> now.
  2. Calibration check. In dry hours (no fog/rain code, relative humidity < 75 %) of the winter
     months (Nov-Feb), fit log PM2.5 = a + b log(extinction) on the reference monitor years, where
     extinction = 3.912 / visibility (Koschmieder). The median residual of the calibrated sensor
     network winter under that fit says how its level compares with the reference at the same
     visibility: 0 % means the calibration carries the reference level. Day-block bootstrap CI.
  3. A daily log for the current season (from 1 Dec 2026): airport visibility and codes next to
     the live calibrated PM2.5, and, if the team has logged observations, their visibility category
     next to the airport's for the same hour.

Run after `python -m src.fetch_metar`:  python -m src.visibility_check
"""
import json

import numpy as np
import pandas as pd

from src.config import PROCESSED, RAW, RESULTS, ROOT

FIG = ROOT / "reports" / "figures"
METAR = RAW / "weather" / "metar_opla.parquet"
LIVE_OBS = ROOT / "data" / "live" / "observations.csv"
TEAM_LOG = ROOT / "data" / "local_log" / "observation_log.csv"
SEASON_START = pd.Timestamp("2026-12-01", tz="Asia/Karachi")
WINTER = (11, 12, 1, 2)
BINS = [0, 1, 2, 3, 5, np.inf]
BIN_LABELS = ["< 1 km", "1-2 km", "2-3 km", "3-5 km", ">= 5 km"]
WX_ORDER = ["smoke", "haze", "mist", "fog", "dust", "rain", "none"]
RNG = np.random.default_rng(0)


def weather_class(codes):
    t = codes.split()
    if any(k in c for c in t for k in ("RA", "DZ", "TS", "SN", "GR", "SH")):
        return "rain"
    if any("FG" in c for c in t):
        return "fog"
    if any("DU" in c or "SA" in c for c in t):
        return "dust"
    if any("FU" in c for c in t):
        return "smoke"
    if any("HZ" in c for c in t):
        return "haze"
    if any("BR" in c for c in t):
        return "mist"
    return "none"


def hourly_metar():
    m = pd.read_parquet(METAR)
    m = m[m.vis_km.notna()].copy()
    m["time"] = m.valid.dt.floor("h")
    m = m.sort_values("valid").groupby("time").last()          # latest report in each hour
    m["wx"] = m.wxcodes.map(weather_class)
    m["vis_bin"] = pd.cut(m.vis_km.round(1), BINS, right=False, labels=BIN_LABELS)
    return m[["vis_km", "wxcodes", "wx", "vis_bin"]]


def pm_series():
    ref = pd.read_parquet(PROCESSED / "lahore_hourly.parquet")
    net = pd.read_parquet(PROCESSED / "lahore_network_hourly.parquet")
    keep = ["pm25", "w_relative_humidity_2m"]           # pm25 is the measured value, NaN when missing
    ref = ref[keep].assign(source="reference")
    net = net[keep].assign(source="network")
    net = net[net.index > ref[ref.pm25.notna()].index.max()]   # no overlap between the two periods
    return pd.concat([ref, net]).rename(columns={"w_relative_humidity_2m": "rh"})


def calibration_check(j):
    w = j[j.index.month.isin(WINTER) & j.pm25.gt(0) & j.wx.isin(["smoke", "haze", "mist", "none"])
          & (j.rh < 75) & (j.vis_km < 5)].copy()
    w["lpm"], w["lext"] = np.log(w.pm25), np.log(3.912 / w.vis_km.clip(lower=0.1))
    ref, net = w[w.source == "reference"], w[w.source == "network"]
    b, a = np.polyfit(ref.lext, ref.lpm, 1)
    a += np.median(ref.lpm - (a + b * ref.lext))         # centre: reference median offset = 0 %
    pct = lambda v: round(100 * (np.exp(v) - 1), 1)
    res = net.lpm - (a + b * net.lext)
    day = net.index.floor("D")
    days = day.unique()
    by_day = {d: res[day == d].values for d in days}
    offset, ci = None, None
    if len(days) >= 10:
        boots = [np.median(np.concatenate([by_day[d] for d in RNG.choice(days, len(days))])) for _ in range(2000)]
        offset, ci = pct(np.median(res)), [pct(q) for q in np.percentile(boots, [2.5, 97.5])]
    med_bin = w.groupby(["vis_bin", "source"], observed=True).pm25.median().unstack().round(0)
    n_bin = w.groupby(["vis_bin", "source"], observed=True).size().unstack().fillna(0).astype(int)
    ref_res = ref.lpm - (a + b * ref.lext)
    return w, {
        "definition": "winter (Nov-Feb) dry hours: no fog/rain code, RH < 75 %, airport visibility < 5 km",
        "fit_on_reference": {"slope": round(float(b), 3), "intercept": round(float(a), 3), "n_hours": int(len(ref)),
                             "r": round(float(np.corrcoef(ref.lext, ref.lpm)[0, 1]), 3),
                             "years": f"{ref.index.min():%b %Y} – {ref.index.max():%b %Y}"},
        "network_vs_reference_at_same_visibility_pct": offset,
        "ci95_pct": ci,
        "n_network_hours": int(len(net)), "n_network_days": int(len(days)),
        "network_period": f"{net.index.min():%b %Y} – {net.index.max():%b %Y}" if len(net) else None,
        "reference_year_spread_pct": {str(y): pct(np.median(g)) for y, g in
                                      ref_res.groupby(ref_res.index.year - (ref_res.index.month <= 2))},
        "median_pm25_by_visibility": {str(k): {s: (None if pd.isna(v) else float(v)) for s, v in r.items()}
                                      for k, r in med_bin.iterrows()},
        "n_by_visibility": {str(k): r.to_dict() for k, r in n_bin.iterrows()},
    }


def season_log(m):
    out = {"season_start": str(SEASON_START.date()), "days": []}
    s = m[m.index >= SEASON_START.tz_convert("UTC")].copy()
    if s.empty:
        return out, None
    live = pd.Series(dtype=float)
    if LIVE_OBS.exists():
        live = pd.read_csv(LIVE_OBS, parse_dates=["time"]).set_index("time")["pm25"]
    s["pm25"] = live.reindex(s.index)
    s["date"] = s.index.tz_convert("Asia/Karachi").date
    days = []
    for d, g in s.groupby("date"):
        wx = g.wx[g.wx != "none"]
        days.append({"date": str(d), "reports": int(len(g)), "min_vis_km": round(float(g.vis_km.min()), 1),
                     "median_vis_km": round(float(g.vis_km.median()), 1),
                     "main_weather": wx.mode().iloc[0] if len(wx) else "none",
                     "pm25_daily_mean": None if g.pm25.isna().all() else round(float(g.pm25.mean()), 0),
                     "pm25_hours": int(g.pm25.notna().sum())})
    out["days"] = days
    ok = s.pm25.notna()
    if ok.sum() >= 10:
        out["hourly_spearman_vis_vs_pm25"] = round(float(s.vis_km[ok].corr(s.pm25[ok], method="spearman")), 3)
        out["n_hours"] = int(ok.sum())
    return out, s


def team_vs_airport(m):
    if not TEAM_LOG.exists():
        return None
    d = pd.read_csv(TEAM_LOG, dtype=str).fillna("")
    if d.empty:
        return {"entries": 0}
    t = pd.to_datetime(d.date_local + " " + d.time_local, format="%Y-%m-%d %H:%M")
    d["time"] = t.dt.tz_localize("Asia/Karachi").dt.tz_convert("UTC").dt.floor("h")
    d = d[~d.area.str.lower().str.contains("islamabad|rawalpindi|peshawar|karachi")]
    d = d.join(m[["vis_km", "wx"]], on="time")
    ok = d.vis_km.notna()
    order = ["clear", "hazy", "smog", "severe"]
    return {"entries": int(len(d)), "with_airport_report": int(ok.sum()),
            "median_airport_vis_km_by_team_category": {k: round(float(d.vis_km[ok & (d.visibility == k)].median()), 1)
                                                       for k in order if (ok & (d.visibility == k)).any()}}


def plot(w, season):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    two = season is not None and season.pm25.notna().sum() >= 10
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(8 if two else 5, 3), squeeze=False)
    ax = axes[0, 0]
    x = np.arange(len(BIN_LABELS) - 1)
    span = lambda src: f"{w[w.source == src].index.min():%b %Y} - {w[w.source == src].index.max():%b %Y}"
    for k, (src, col, lab) in enumerate((("reference", "#222", f"Reference monitor, {span('reference')}"),
                                         ("network", "#1f5fa8", f"Calibrated network, {span('network')}"))):
        g = w[w.source == src].groupby("vis_bin", observed=False).pm25
        q = g.quantile([.25, .5, .75]).unstack().reindex(BIN_LABELS[:-1])
        off = -0.1 + 0.2 * k
        ax.errorbar(x + off, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], fmt="o", ms=4, color=col,
                    capsize=2, lw=1, label=lab)
    ax.set_xticks(x, BIN_LABELS[:-1])
    ax.set_xlabel("Airport visibility (dry hours, Nov-Feb months)")
    ax.set_ylabel("PM2.5 (µg/m³), median and IQR")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("(a) Same visibility, same PM2.5 level?", fontsize=9, loc="left")
    if two:
        ax = axes[0, 1]
        s = season.asfreq("h")          # keep missing hours as gaps in the line
        ax.plot(s.index.tz_convert("Asia/Karachi"), s.pm25, color="#222", lw=1, label="PM2.5 (network)")
        ax.set_ylabel("PM2.5 (µg/m³)")
        a2 = ax.twinx()
        a2.plot(season.index.tz_convert("Asia/Karachi"), season.vis_km, color="#1f5fa8", lw=1, label="visibility")
        a2.set_ylabel("Airport visibility (km)", color="#1f5fa8")
        a2.invert_yaxis()
        a2.spines["top"].set_visible(False)
        ax.set_title("(b) This season, hourly (visibility axis inverted)", fontsize=9, loc="left")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz="Asia/Karachi"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5, tz="Asia/Karachi"))
        ax.set_xlabel("Pakistan time")
    fig.tight_layout()
    fig.savefig(FIG / "airport_visibility.png", dpi=200)


def main():
    m = hourly_metar()
    pm = pm_series()
    j = m.join(pm, how="inner")
    j = j[j.pm25.notna()]
    win = j[j.index.month.isin(WINTER)]
    by_wx = pd.concat([j.groupby("wx").pm25.agg(["median", "size"]),
                       win.groupby("wx").pm25.agg(["median", "size"]).add_prefix("winter_")], axis=1)
    by_wx = by_wx.reindex([k for k in WX_ORDER if k in by_wx.index])
    w, cal = calibration_check(j)
    season, s = season_log(m)
    out = {
        "metar_reports_hours": int(len(m)), "metar_period": f"{m.index.min():%Y-%m-%d} .. {m.index.max():%Y-%m-%d %H:%M} UTC",
        "hours_joined_with_pm25": int(len(j)),
        "median_pm25_by_weather_code": {k: {"median": round(float(r["median"]), 0), "hours": int(r["size"]),
                                            "winter_median": None if pd.isna(r.winter_median) else round(float(r.winter_median), 0),
                                            "winter_hours": int(0 if pd.isna(r.winter_size) else r.winter_size)}
                                        for k, r in by_wx.iterrows()},
        "spearman_vis_vs_pm25_dry_winter": {src: round(float(g.vis_km.corr(g.pm25, method="spearman")), 3)
                                            for src, g in w.groupby("source")},
        "calibration_check": cal,
        "this_season": season,
        "team_log_vs_airport": team_vs_airport(m),
    }
    (RESULTS / "visibility_check.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "this_season"}, indent=1, default=str))
    print("season days:", len(season["days"]))
    plot(w, s)


if __name__ == "__main__":
    main()
