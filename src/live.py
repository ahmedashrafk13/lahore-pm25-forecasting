"""Live, prospective forecasting for Lahore.

Every run:
  1. pulls the last ~4 days of hourly PM2.5 from the most reliable network sensors (OpenAQ v3),
     takes the median, and calibrates it to reference level (link-2 coefficients),
  2. pulls past + forecast weather (Open-Meteo forecast API, past_days=4, forecast_days=2),
  3. builds model inputs with the TRAINING normalisation and runs the frozen ensemble,
  4. appends the forecast to data/live/forecast_log.csv and scores older forecasts whose
     target hour has now been observed (data/live/scored.csv).

Nothing here ever changes the model: this is a prospective test on data that did not exist
when the model was trained.

Run once: python -m src.live            (the dashboard calls the same functions hourly)
"""
import json
import time

import numpy as np
import pandas as pd
import pyarrow  # noqa: F401  (DLL order: Arrow before torch on Windows)
import requests
import torch

from src.config import LAHORE, OPENAQ_KEY, RAW, RESULTS, DATA, LOOKBACK
from src.features import build_problem, WEATHER, FUT_WEATHER, CAL, fire_cols, H
from src.build_dataset import calendar
from src.models import build

LIVE = DATA / "live"
LIVE.mkdir(parents=True, exist_ok=True)
API = "https://api.openaq.org/v3"
N_SENSORS = 25


# --------------------------------------------------------------------------- PM2.5
def oaq(path, **params):
    """OpenAQ GET with retries; returns parsed JSON or None (never raises on a bad response)."""
    for attempt in range(4):
        try:
            r = requests.get(f"{API}{path}", headers={"X-API-Key": OPENAQ_KEY}, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (attempt + 1))
    return None


def best_sensors():
    """Most reliable network locations (by hours of data in the archive) -> pm25 sensor ids."""
    cache = LIVE / "sensors.json"
    if cache.exists():
        return json.loads(cache.read_text())
    net = pd.read_parquet(DATA / "processed" / "network_hourly.parquet")
    calib = json.loads((RESULTS / "network_calibration.json").read_text())
    dropped = set(calib["network"]["dropped_low_corr"])
    meta = pd.read_csv(RAW / "openaq" / "meta_lahore.csv")
    rows = []
    for loc in meta.id:
        p = RAW / "openaq" / f"loc_{loc}.parquet"
        if loc in dropped or not p.exists():
            continue
        d = pd.read_parquet(p, columns=["datetime", "parameter"])
        d = d[(d.parameter == "pm25") & (d.datetime > net.index.max() - pd.Timedelta(days=60))]
        rows.append((int(loc), len(d)))
    top = [loc for loc, n in sorted(rows, key=lambda r: -r[1])[:N_SENSORS] if n > 0]
    sensors = []
    for loc in top:
        d = oaq(f"/locations/{loc}/sensors")
        if d:
            sensors += [s["id"] for s in d["results"] if s["parameter"]["name"] == "pm25"]
        time.sleep(1.1)
    cache.write_text(json.dumps(sensors))
    return sensors


def sensor_hours(sid, since):
    d = oaq(f"/sensors/{sid}/hours", datetime_from=since.strftime("%Y-%m-%dT%H:%M:%SZ"), limit=500)
    res = (d or {}).get("results", [])
    if not res:
        return None
    t = pd.to_datetime([x["period"]["datetimeTo"]["utc"] for x in res], utc=True).floor("h")
    # OpenAQ stamps hourly averages by the END of the averaging period, both in the S3 archive
    # used for training and here, so live inputs align with training inputs.
    return pd.Series([x["value"] for x in res], index=t)


def live_pm(met, hours=96):
    since = pd.Timestamp.now("UTC").floor("h") - pd.Timedelta(hours=hours)
    series = {}
    for sid in best_sensors():
        s = sensor_hours(sid, since)
        if s is not None:
            series[sid] = s[~s.index.duplicated()]
        time.sleep(1.1)   # OpenAQ: 60 requests / minute
    df = pd.DataFrame(series)
    df = df.mask((df <= 0) | (df > 2000))
    n = df.notna().sum(axis=1)
    med = df.median(axis=1).where(n >= 3)
    beta = np.array(json.loads((RESULTS / "network_calibration.json").read_text())["coefficients"]["link2"])
    rh = met["w_relative_humidity_2m"].reindex(med.index) / 100
    T = met["w_temperature_2m"].reindex(med.index) / 10
    X = np.column_stack([np.ones(len(med)), np.log1p(med.to_numpy()), rh, rh ** 2, T])
    return pd.DataFrame({"pm25": np.expm1(X @ beta), "raw_median": med, "n_sensors": n})


# --------------------------------------------------------------------------- weather
def live_weather(past_days=5):
    vars_ = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
             "precipitation", "wind_speed_10m", "wind_direction_10m", "boundary_layer_height",
             "shortwave_radiation", "cloud_cover"]
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params=dict(
        latitude=LAHORE["lat"], longitude=LAHORE["lon"], hourly=",".join(vars_),
        past_days=past_days, forecast_days=3, timezone="GMT"))
    r.raise_for_status()
    w = pd.DataFrame(r.json()["hourly"])
    w["time"] = pd.to_datetime(w["time"], utc=True)
    w = w.set_index("time")
    w.columns = [f"w_{c}" for c in w.columns]
    wd = np.deg2rad(w.pop("w_wind_direction_10m"))
    ws = w["w_wind_speed_10m"]
    w["w_u"], w["w_v"] = -ws * np.sin(wd), -ws * np.cos(wd)
    w["w_ventilation"] = w["w_boundary_layer_height"] * ws / 3.6
    return w.interpolate(limit=3)


# --------------------------------------------------------------------------- model
class Ensemble:
    def __init__(self, tag="smogcast", model="smogcast", use_fire=False):
        self.tag = tag
        self.prob = build_problem(use_fire=use_fire)      # training normalisation stats
        self.cols, self.fut_cols = self.prob.past_cols, self.prob.fut_cols
        self.models = []
        for ck in sorted((RESULTS / "checkpoints").glob(f"{tag}__s*.pt")):
            kw = dict(pm_mu=self.prob.mu["pm_log"], pm_sd=self.prob.sd["pm_log"]) if model == "smogcast" else {}
            m = build(model, len(self.cols), len(self.fut_cols), H, **kw)
            m.load_state_dict(torch.load(ck, map_location="cpu"))
            m.eval()
            self.models.append(m)
        if not self.models:
            raise FileNotFoundError(f"no checkpoints for {tag}")

    def inputs(self, pm, met, t0):
        idx = pd.date_range(t0 - pd.Timedelta(hours=LOOKBACK - 1), t0, freq="h", tz="UTC")
        fidx = pd.date_range(t0 + pd.Timedelta(hours=1), periods=H, freq="h", tz="UTC")
        y = np.log1p(pm["pm25"].reindex(idx))
        obs = y.notna()
        last = pd.Series(np.where(obs, np.arange(len(y)), np.nan), index=idx).ffill()
        delta = (np.arange(len(y)) - last).fillna(72).clip(0, 72)
        past = pd.DataFrame(index=idx)
        past["pm_log"] = y.ffill().fillna(self.prob.mu["pm_log"])
        past["pm_mask"] = obs.astype(float)
        past["pm_delta"] = np.log1p(delta)
        past = past.join(met.reindex(idx)[WEATHER]).join(calendar(idx))
        for c in self.cols:
            if c not in past:
                past[c] = self.prob.mu.get(c, 0.0)   # e.g. fire columns if unavailable
        past = past[self.cols]
        fut = met.reindex(fidx)[FUT_WEATHER].join(calendar(fidx))[self.fut_cols]
        mu, sd = pd.Series(self.prob.mu), pd.Series(self.prob.sd)
        P = ((past - mu[self.cols]) / sd[self.cols]).fillna(0).to_numpy(np.float32)
        F = ((fut - mu[self.fut_cols]) / sd[self.fut_cols]).fillna(0).to_numpy(np.float32)
        return torch.tensor(P)[None], torch.tensor(F)[None], fidx

    @torch.no_grad()
    def __call__(self, pm, met, t0):
        P, F, fidx = self.inputs(pm, met, t0)
        q = np.mean([m(P, F)[0].numpy() for m in self.models], 0)   # [H, 3] log space
        z = np.expm1(q)
        return pd.DataFrame({"valid": fidx, "lead": np.arange(1, H + 1),
                             "q05": z[:, 0], "q50": z[:, 1], "q95": z[:, 2]})


# --------------------------------------------------------------------------- loop
def default_ensemble():
    try:   # final tuned 3-seed ensemble if trained, else the provisional default model
        return Ensemble(tag="smogcast")
    except FileNotFoundError:
        return Ensemble(tag="default_smogcast")


def issue(ens=None):
    ens = ens or default_ensemble()
    met = live_weather()
    pm = live_pm(met)
    observed = pm["pm25"].dropna()
    t0 = observed.index.max()
    fc = ens(pm, met, t0)
    fc.insert(0, "issued", t0)
    fc["persistence"] = observed.iloc[-1]
    fc["model"] = f"{ens.tag} x{len(ens.models)}"
    log = LIVE / "forecast_log.csv"
    done = set()
    if log.exists():
        old = pd.read_csv(log, usecols=["issued", "model"])
        done = set(zip(pd.to_datetime(old.issued, utc=True), old.model))
    if (t0, fc["model"].iloc[0]) not in done:   # one forecast per issue hour and model
        fc.to_csv(log, mode="a", header=not log.exists(), index=False)
    obs_log = LIVE / "observations.csv"
    old = pd.read_csv(obs_log, parse_dates=["time"], index_col="time") if obs_log.exists() else pd.DataFrame()
    allobs = pd.concat([old, pm.rename_axis("time")])
    allobs = allobs[~allobs.index.duplicated(keep="last")].sort_index()
    allobs.to_csv(obs_log)
    score()
    return fc, pm, met


def score():
    log, obs = LIVE / "forecast_log.csv", LIVE / "observations.csv"
    if not (log.exists() and obs.exists()):
        return None
    f = pd.read_csv(log, parse_dates=["issued", "valid"])
    o = pd.read_csv(obs, parse_dates=["time"]).set_index("time")["pm25"]
    f["y"] = f["valid"].map(o)
    s = f.dropna(subset=["y"])
    s.to_csv(LIVE / "scored.csv", index=False)
    return s


if __name__ == "__main__":
    fc, pm, _ = issue()
    print(pm.tail(6).round(1))
    print(fc[fc.lead.isin([6, 12, 24])].round(1))
