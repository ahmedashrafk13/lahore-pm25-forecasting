"""Join the team's local observation log with the measured PM2.5 and the forecast issued earlier.

For each Lahore entry at local time T (rounded down to the hour, converted to UTC):
  measured   calibrated network PM2.5 at T (data/live/observations.csv)
  forecast   the most recent forecast issued at least MIN_LEAD hours before T for hour T
             (data/live/forecast_log.csv), i.e. what the model said before anyone looked outside

Checks reported (descriptive only; the log is small and subjective):
  * do visibility categories order the measured PM2.5 as expected (clear < hazy < smog < severe)?
  * "smog or severe" reported vs measured PM2.5 > 125 (EPA 'Unhealthy' and above)
  * the same against the earlier forecast's median, and 90% interval coverage of the measurement
  * own PM2.5 readings (apps, purifiers) vs the calibrated network

Run: python -m src.obs_log
"""
import json

import numpy as np
import pandas as pd

from src.config import ROOT, RESULTS

LOG = ROOT / "data" / "local_log" / "observation_log.csv"
LIVE = ROOT / "data" / "live"
FIG = ROOT / "reports" / "figures"
MIN_LEAD = 6
VIS = ["clear", "hazy", "smog", "severe"]
YESNO = {"yes", "no"}


def load_log():
    d = pd.read_csv(LOG, dtype=str).fillna("")
    problems = []
    for i, r in d.iterrows():
        if r.visibility.strip().lower() not in VIS:
            problems.append(f"row {i + 2}: visibility '{r.visibility}' not in {VIS}")
        for c in ("smoke_smell", "fog", "burning_seen"):
            if r[c].strip().lower() not in YESNO:
                problems.append(f"row {i + 2}: {c} '{r[c]}' must be yes/no")
    if problems:
        raise SystemExit("observation_log.csv has problems:\n  " + "\n  ".join(problems))
    local = pd.to_datetime(d.date_local + " " + d.time_local, format="%Y-%m-%d %H:%M")
    d["time_utc"] = local.dt.tz_localize("Asia/Karachi").dt.tz_convert("UTC").dt.floor("h")
    d["visibility"] = d.visibility.str.strip().str.lower()
    d["own_reading_pm25"] = pd.to_numeric(d.own_reading_pm25, errors="coerce")
    d["in_lahore"] = ~d.area.str.lower().str.contains("islamabad|rawalpindi|h-12|peshawar|karachi")
    return d


def main():
    d = load_log()
    if d.empty:
        print("observation_log.csv has no entries yet - see docs/OBSERVATION_LOG.md")
        (RESULTS / "obs_log_summary.json").write_text(json.dumps({"entries": 0}))
        return
    obs = pd.read_csv(LIVE / "observations.csv", parse_dates=["time"]).set_index("time")["pm25"]
    fc = pd.read_csv(LIVE / "forecast_log.csv", parse_dates=["issued", "valid"])
    fc = fc[(fc.valid - fc.issued) >= pd.Timedelta(hours=MIN_LEAD)]
    rows = []
    for _, r in d.iterrows():
        f = fc[fc.valid == r.time_utc].sort_values("issued")
        f = f.iloc[-1] if len(f) else None
        rows.append({**r.to_dict(), "measured_pm25": obs.get(r.time_utc, np.nan),
                     "fc_issued": None if f is None else f.issued, "fc_lead_h": None if f is None else f.lead,
                     "fc_q05": np.nan if f is None else f.q05, "fc_q50": np.nan if f is None else f.q50,
                     "fc_q95": np.nan if f is None else f.q95, "fc_model": None if f is None else f.model})
    j = pd.DataFrame(rows)
    j.to_csv(RESULTS / "obs_log_joined.csv", index=False)

    L = j[j.in_lahore]
    smog = L.visibility.isin(["smog", "severe"])
    m_ok, f_ok = L.measured_pm25.notna(), L.fc_q50.notna()
    summ = {
        "entries": int(len(j)), "lahore_entries": int(len(L)),
        "days": int(j.date_local.nunique()), "observers": sorted(j.observer.unique().tolist()),
        "median_measured_by_visibility": L[m_ok].groupby("visibility").measured_pm25.median().round(0).to_dict(),
        "n_by_visibility": L.visibility.value_counts().to_dict(),
        "smog_reported_vs_measured_gt125": pd.crosstab(smog[m_ok], L[m_ok].measured_pm25 > 125).to_dict()
        if m_ok.any() else {},
        "smog_reported_vs_forecast_gt125": pd.crosstab(smog[f_ok], L[f_ok].fc_q50 > 125).to_dict()
        if f_ok.any() else {},
        "forecast_interval_coverage": None,
        "own_reading_vs_network_median_abs_diff": None,
    }
    both = L.measured_pm25.notna() & L.fc_q50.notna()
    if both.any():
        cov = ((L.measured_pm25 >= L.fc_q05) & (L.measured_pm25 <= L.fc_q95))[both]
        summ["forecast_interval_coverage"] = {"n": int(both.sum()), "coverage": round(float(cov.mean()), 3),
                                              "mae_median": round(float((L.fc_q50 - L.measured_pm25)[both].abs().mean()), 1)}
    own = L.own_reading_pm25.notna() & L.measured_pm25.notna()
    if own.any():
        summ["own_reading_vs_network_median_abs_diff"] = {
            "n": int(own.sum()), "median_abs_diff": round(float((L.own_reading_pm25 - L.measured_pm25)[own].abs().median()), 1)}
    (RESULTS / "obs_log_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))

    if len(L[m_ok]) >= 5:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for k, v in enumerate(VIS):
            g = L[m_ok & (L.visibility == v)]
            ax.scatter(np.full(len(g), k) + np.random.default_rng(k).uniform(-.12, .12, len(g)),
                       g.measured_pm25, s=22, color="#222", label="measured" if k == 0 else None)
            g2 = L[f_ok & (L.visibility == v)]
            ax.scatter(np.full(len(g2), k) + .25, g2.fc_q50, s=22, marker="x", color="#1f5fa8",
                       label=f"forecast issued >= {MIN_LEAD} h earlier" if k == 0 else None)
        for b in (35.4, 55.4, 125.4, 225.4):
            ax.axhline(b, color="#999", lw=.6, ls="--")
        ax.set_xticks(range(len(VIS)), [f"{v}\n(n={int((L.visibility == v).sum())})" for v in VIS])
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.set_title("Team observations vs measured and forecast PM2.5 (Lahore)", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / "obs_log.png", dpi=200)


if __name__ == "__main__":
    main()
