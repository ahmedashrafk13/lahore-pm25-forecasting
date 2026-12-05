"""Live forecast dashboard.

    .venv/Scripts/python -m uvicorn app.server:app --port 8000
    open http://localhost:8000

A background thread issues a new forecast every hour (at :15) and scores old ones, so the page
shows a growing, honest, prospective track record - not cherry-picked examples.
"""
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from src import live

app = FastAPI(title="SmogCast Lahore")
STATE = {"ens": None, "last_error": None, "last_run": None}
HERE = Path(__file__).parent


def aqi_category(pm):
    """US EPA PM2.5 breakpoints (2024 revision)."""
    for hi, name in ((9.0, "Good"), (35.4, "Moderate"), (55.4, "Unhealthy for sensitive groups"),
                     (125.4, "Unhealthy"), (225.4, "Very unhealthy")):
        if pm <= hi:
            return name
    return "Hazardous"


def run_once():
    try:
        if STATE["ens"] is None:
            STATE["ens"] = live.default_ensemble()
        live.issue(STATE["ens"])
        STATE["last_error"] = None
    except Exception:  # noqa: BLE001 - keep serving the last good forecast
        STATE["last_error"] = traceback.format_exc(limit=3)
    STATE["last_run"] = pd.Timestamp.now("UTC").isoformat()


def loop():
    while True:
        run_once()
        now = pd.Timestamp.now("UTC")
        nxt = (now.floor("h") + pd.Timedelta(minutes=75)) if now.minute >= 15 else now.floor("h") + pd.Timedelta(minutes=15)
        time.sleep(max(60, (nxt - now).total_seconds()))


@app.on_event("startup")
def start():
    threading.Thread(target=loop, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/state")
def state():
    log, obs = live.LIVE / "forecast_log.csv", live.LIVE / "observations.csv"
    if not log.exists():
        return JSONResponse({"ready": False, "error": STATE["last_error"]})
    f = pd.read_csv(log, parse_dates=["issued", "valid"])
    latest = f[f.issued == f.issued.max()]
    o = pd.read_csv(obs, parse_dates=["time"]).set_index("time").sort_index()
    o = o[o.index >= o.index.max() - pd.Timedelta(hours=72)]
    s = live.score()
    track = []
    if s is not None and "model" in s:
        s = s[s.model == latest.model.iloc[0]]          # track record of the CURRENT model only
    if s is not None and len(s):
        for lead in (6, 12, 24):
            g = s[s.lead == lead]
            if len(g):
                track.append({"lead": lead, "n": int(len(g)),
                              "mae_model": float(np.mean(np.abs(g.q50 - g.y))),
                              "mae_persistence": float(np.mean(np.abs(g.persistence - g.y))),
                              "coverage90": float(np.mean((g.y >= g.q05) & (g.y <= g.q95)))})
    cards = []
    for lead in (6, 12, 24):
        r = latest[latest.lead == lead].iloc[0]
        cards.append({"lead": lead, "valid": r.valid.isoformat(), "q05": r.q05, "q50": r.q50,
                      "q95": r.q95, "category": aqi_category(r.q50)})
    return {
        "ready": True, "issued": latest.issued.iloc[0].isoformat(), "last_run": STATE["last_run"],
        "error": STATE["last_error"], "cards": cards,
        "forecast": latest[["valid", "q05", "q50", "q95"]].assign(valid=lambda d: d.valid.map(lambda t: t.isoformat())).to_dict("records"),
        "observed": [{"time": t.isoformat(), "pm25": (None if pd.isna(v) else float(v)), "n": int(n)}
                     for t, v, n in zip(o.index, o.pm25, o.n_sensors.fillna(0))],
        "track": track,
        "first_issue": f.issued.min().isoformat(), "n_issues": int(f.issued.nunique()),
        "model": str(latest.model.iloc[0]) if "model" in latest else "",
    }
