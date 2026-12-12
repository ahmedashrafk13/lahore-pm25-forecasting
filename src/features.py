"""Shared problem definition used by EVERY model (baselines and neural nets), so that all
comparisons are on identical issue times, horizons and targets.

Forecast problem
----------------
At issue time t (UTC hour) we know: PM2.5 up to t, past weather up to t, fires detected up to
t-3h, and a weather FORECAST for t+1..t+24. We predict y_{t+1..t+24} (log1p ug/m3), and report
the 6/12/24 h horizons.

Valid issue time: at least one PM2.5 observation in (t-24h, t]. The target y_{t+h} is scored only
where it was actually observed (no imputed targets).

Weather-forecast variants for the future window (`future_weather`):
  "oracle"  ERA5 reanalysis at t+k (NOT available at issue time - upper bound only)
  "issued"  real forecast issued ~24-48 h before (Open-Meteo previous-runs, day-1 lead; 2022->)
  "noisy"   ERA5 + Gaussian noise whose per-variable std matches the measured issued-vs-ERA5
            error on the validation period (2024-01-19..2024-06-30). Used to TRAIN models that
            will receive issued forecasts at test time.
  "none"    no future weather (ablation)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import PROCESSED, RAW, RESULTS, LOOKBACK, SPLITS

WEATHER = ["w_temperature_2m", "w_relative_humidity_2m", "w_dew_point_2m", "w_surface_pressure",
           "w_precipitation", "w_wind_speed_10m", "w_boundary_layer_height",
           "w_shortwave_radiation", "w_cloud_cover", "w_u", "w_v", "w_ventilation"]
# Future (forecast-window) weather: issued forecasts do not archive boundary-layer height, so BLH and
# the ventilation index are used as PAST inputs only, for every variant (keeps variants comparable).
FUT_WEATHER = [c for c in WEATHER if c not in ("w_boundary_layer_height", "w_ventilation")]
CAL = ["cal_hour_sin", "cal_hour_cos", "cal_doy_sin", "cal_doy_cos", "cal_weekend"]
H = 24  # forecast window length


def fire_cols(df):
    return [c for c in df.columns if c.startswith("fire_upwind_")]


def upwind_cols(df):
    return [c for c in df.columns if c.startswith("up_")]


def load_table(name="lahore_hourly"):
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def issued_weather(index, path=None):
    """Real day-1-lead forecasts re-expressed with the same derived variables as ERA5."""
    p = pd.read_parquet(path or RAW / "weather" / "prevrun_day1.parquet")
    p.columns = [f"w_{c.replace('_previous_day1', '')}" for c in p.columns]
    wd = np.deg2rad(p["w_wind_direction_10m"])
    ws = p["w_wind_speed_10m"]
    p["w_u"], p["w_v"] = -ws * np.sin(wd), -ws * np.cos(wd)
    p["w_ventilation"] = p["w_boundary_layer_height"] * ws / 3.6
    return p.reindex(index)[FUT_WEATHER].interpolate(limit=6)


def forecast_error_std(df, issued):
    """Per-variable std of (issued - ERA5). Full issued archives start 2024-01-19, so this is
    measured on the VALIDATION period only (2024-01-19 .. end of val) - never on test."""
    a, b = "2024-01-19", SPLITS["val"][1]
    err = (issued.loc[a:b] - df.loc[a:b, FUT_WEATHER])
    return err.std().fillna(0)


@dataclass
class Problem:
    df: pd.DataFrame
    past_cols: list
    fut_cols: list
    y: np.ndarray                     # log1p pm25 (nan where missing)
    past: np.ndarray                  # normalised past-feature table [T, Fp]
    fut: dict                         # variant -> normalised future-feature table [T, Ff]
    mu: dict = field(default_factory=dict)
    sd: dict = field(default_factory=dict)
    noise_std: np.ndarray = None      # in normalised units, for the "noisy" variant

    def issue_times(self, split, require_target=True):
        """Indices t valid for a split (issue time AND its whole target window inside the split)."""
        s = (self.df["split"] == split).to_numpy()
        n = len(self.df)
        obs = ~np.isnan(self.y)
        recent = pd.Series(obs).rolling(24, min_periods=1).max().to_numpy() > 0
        t = np.arange(LOOKBACK, n - H)
        ok = s[t] & s[t + H] & recent[t]
        if require_target:
            any_target = np.zeros(len(t), bool)
            for h in (6, 12, 24):
                any_target |= obs[t + h]
            ok &= any_target
        return t[ok]


def build_problem(use_weather=True, use_fire=False, use_mask=True, impute="locf",
                  table="lahore_hourly", stats_from=None, use_upwind=False):
    """Feature switches implement the ablations: weather / fire / missingness indicators.
    `stats_from`: reuse normalisation statistics of another Problem (e.g. the training problem
    when building the prospective network test set), so inputs are scaled identically."""
    df = load_table(table)
    if table.startswith("city_"):   # other cities carry their own issued-forecast file
        df.attrs["issued_path"] = RAW / "weather" / f"prevrun_day1_{table.split('_')[1]}.parquet"
    if table.startswith("igp_"):    # regional pretraining sites: ERA5 only (no issued archive pre-2024);
        df.attrs["issued_path"] = RAW / "weather" / "__no_issued_archive__.parquet"   # -> skipped below
    y = np.log1p(df["pm25"].to_numpy())
    obs = ~np.isnan(y)

    # --- PM2.5 history channel(s)
    ys = pd.Series(y, index=df.index)
    # Imputation must never look past t, so only causal schemes are allowed.
    if impute == "locf":
        filled = ys.ffill()
    elif impute == "mean":
        filled = ys.fillna(ys[df.split == "train"].mean())
    else:
        raise ValueError(impute)
    last_obs_idx = pd.Series(np.where(obs, np.arange(len(y)), np.nan)).ffill().to_numpy()
    delta = np.arange(len(y)) - last_obs_idx           # hours since last real observation
    delta = np.nan_to_num(delta, nan=72.0).clip(0, 72)

    past = pd.DataFrame({"pm_log": filled.to_numpy()}, index=df.index)
    if use_mask:
        past["pm_mask"] = obs.astype(float)
        past["pm_delta"] = np.log1p(delta)
    if use_weather:
        past = past.join(df[WEATHER])
    if use_fire:
        if not fire_cols(df):
            raise RuntimeError("use_fire=True but the table has no fire columns (FIRMS missing?)")
        past = past.join(df[fire_cols(df)])
    if use_upwind:
        if not upwind_cols(df):
            raise RuntimeError("use_upwind=True but the table has no upwind columns")
        past = past.join(df[upwind_cols(df)])
    past = past.join(df[CAL])

    fut_cols = (FUT_WEATHER if use_weather else []) + CAL
    if stats_from is not None:
        mu, sd = pd.Series(stats_from.mu), pd.Series(stats_from.sd)
        train_mean_log = stats_from.mu["pm_log"]
        past["pm_log"] = past["pm_log"].fillna(train_mean_log)
    else:
        train = (df["split"] == "train").to_numpy()
        mu = past[train].mean()
        sd = past[train].std().replace(0, 1)
        for c in CAL + (["pm_mask", "pm_delta"] if use_mask else []):
            mu[c], sd[c] = 0.0, 1.0
    past_n = ((past - mu) / sd).fillna(0).to_numpy(np.float32)

    fut_raw = {"oracle": df[fut_cols]}
    noise_std = None
    if use_weather:
        try:
            iss = issued_weather(df.index, df.attrs.get("issued_path"))
            noise_std = (stats_from.noise_std if stats_from is not None else
                         (forecast_error_std(df, iss) / sd[FUT_WEATHER]).reindex(fut_cols).fillna(0).to_numpy(np.float32))
            # No issued-forecast archive exists before 2024-01-19: fall back to ERA5 there. Any
            # result labelled "issued" is therefore only reported on the test season (fully covered).
            fut_raw["issued"] = iss.fillna(df[FUT_WEATHER]).join(df[CAL])[fut_cols]
        except FileNotFoundError:
            pass
    fut = {k: ((v - mu[fut_cols]) / sd[fut_cols]).fillna(0).to_numpy(np.float32) for k, v in fut_raw.items()}
    if noise_std is not None:   # one fixed noisy copy (for tree models); NNs redraw noise per batch
        rng = np.random.default_rng(12345)
        fut["noisy"] = fut["oracle"] + rng.standard_normal(fut["oracle"].shape).astype(np.float32) * noise_std
    prob = Problem(df=df, past_cols=list(past.columns), fut_cols=fut_cols, y=y, past=past_n,
                   fut=fut, mu=mu.to_dict(), sd=sd.to_dict(), noise_std=noise_std)
    return prob


def windows(prob: Problem, t: np.ndarray, variant="oracle"):
    """Materialise (past, future, target) windows for issue times t (numpy; small batches)."""
    pi = t[:, None] + np.arange(-LOOKBACK + 1, 1)[None, :]
    fi = t[:, None] + np.arange(1, H + 1)[None, :]
    fut_table = prob.fut.get(variant, prob.fut["oracle"])
    return prob.past[pi], fut_table[fi], prob.y[fi]
