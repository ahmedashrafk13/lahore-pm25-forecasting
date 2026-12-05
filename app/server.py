"""Live forecast dashboard.

    .venv/Scripts/python -m uvicorn app.server:app --port 8000
    open http://localhost:8000

A background thread issues a new forecast every hour (at :15) and scores old ones, so the page
shows a growing, honest, prospective track record - not cherry-picked examples.
"""
import csv
import hmac
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from src import live
from src.config import ROOT

app = FastAPI(title="SmogCast Lahore")
STATE = {"ens": None, "last_error": None, "last_run": None}
HERE = Path(__file__).parent

# ------------------------------------------------------------------ observation log (phone form)
OBS_LOG = ROOT / "data" / "local_log" / "observation_log.csv"
OBS_FIELDS = ["date_local", "time_local", "observer", "area", "visibility", "smoke_smell", "fog",
              "burning_seen", "own_reading_pm25", "own_reading_source", "notes", "logged_at_utc"]
OBS_LOCK = threading.Lock()


class Observation(BaseModel):
    """One first-hand observation. The time is set by the server (now, or a few minutes ago), so
    entries cannot be back-dated; `logged_at_utc` records when it was actually submitted."""
    pin: str
    observer: Literal["Ahmed", "Zaid"]
    area: str = Field(min_length=2, max_length=60)
    visibility: Literal["clear", "hazy", "smog", "severe"]
    smoke_smell: Literal["yes", "no"]
    fog: Literal["yes", "no"]
    burning_seen: Literal["yes", "no"]
    minutes_ago: Literal[0, 15, 30, 60, 120] = 0
    own_reading_pm25: Optional[float] = Field(default=None, ge=0, le=2000)
    own_reading_source: str = Field(default="", max_length=80)
    notes: str = Field(default="", max_length=300)


def _check_pin(pin):
    expected = os.environ.get("LOG_PIN", "")
    if not expected or not hmac.compare_digest(pin.strip(), expected):
        raise HTTPException(status_code=403, detail="Wrong PIN")


def _clean(s):
    # keep the CSV safe for Excel (no formula injection) and single-line
    s = " ".join(str(s).split())
    return "'" + s if s and s[0] in "=+-@" else s


@app.get("/log")
def log_page():
    return FileResponse(HERE / "log.html")


@app.post("/api/log")
def add_observation(o: Observation):
    _check_pin(o.pin)
    now = pd.Timestamp.now("UTC")
    t = (now - pd.Timedelta(minutes=o.minutes_ago)).tz_convert("Asia/Karachi")
    row = {"date_local": t.strftime("%Y-%m-%d"), "time_local": t.strftime("%H:%M"), "observer": o.observer,
           "area": _clean(o.area), "visibility": o.visibility, "smoke_smell": o.smoke_smell, "fog": o.fog,
           "burning_seen": o.burning_seen,
           "own_reading_pm25": "" if o.own_reading_pm25 is None else f"{o.own_reading_pm25:g}",
           "own_reading_source": _clean(o.own_reading_source), "notes": _clean(o.notes),
           "logged_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
    with OBS_LOCK:
        new = not OBS_LOG.exists() or OBS_LOG.stat().st_size == 0
        with open(OBS_LOG, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=OBS_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    return {"ok": True, "saved": row}


@app.post("/api/log/recent")
def recent_observations(body: dict):
    _check_pin(str(body.get("pin", "")))
    if not OBS_LOG.exists():
        return {"rows": []}
    d = pd.read_csv(OBS_LOG, dtype=str).fillna("")
    return {"rows": d.tail(8).iloc[::-1].to_dict("records"), "total": int(len(d))}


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
