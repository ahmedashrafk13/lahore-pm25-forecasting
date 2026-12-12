"""Zero-shot cross-city generalisation: models trained ONLY on Lahore are applied, unchanged
(same weights, same Lahore normalisation), to the other US-Consulate reference monitors in
Pakistan over the same test season (2024-07 .. 2025-03).

  Islamabad (OpenAQ 8634) - cleaner, hilly, different meteorology
  Peshawar  (OpenAQ 8088) - polluted, north-west, different source mix
  Karachi   (OpenAQ 8156) - coastal, sea breeze, much lower winter PM

Run:  python -m src.cross_city fetch      (weather for each city)
      python -m src.cross_city build      (city tables)
      python -m src.cross_city eval       (baselines + frozen Lahore models)
"""
import sys

import numpy as np
import pandas as pd
import pyarrow  # noqa: F401
import torch

from src.config import RAW, PROCESSED, RESULTS, SPLITS
from src.build_dataset import load_pm, qc_reference, calendar, assign_split
from src import fetch_weather as fw

CITIES = {"islamabad": (8634, 33.7075, 73.0499), "peshawar": (8088, 34.0035, 71.5444),
          "karachi": (8156, 24.8415, 67.0091)}


def fetch():
    end = pd.Timestamp(SPLITS["test"][1]).normalize()
    for name, (_, lat, lon) in CITIES.items():
        fw.yearly("https://archive-api.open-meteo.com/v1/archive", "2024-01-01", end, fw.VARS,
                  f"era5_{name}", lat=lat, lon=lon)
        fw.yearly("https://previous-runs-api.open-meteo.com/v1/forecast", "2024-01-01", end,
                  [f"{v}_previous_day1" for v in fw.VARS], f"prevrun_day1_{name}", lat=lat, lon=lon)


def build():
    for name, (loc, _, _) in CITIES.items():
        pm, log = qc_reference(load_pm(loc))
        start, end = pd.Timestamp(SPLITS["test"][0], tz="UTC") - pd.Timedelta(days=7), pd.Timestamp(SPLITS["test"][1], tz="UTC")
        index = pd.date_range(start, end, freq="h", tz="UTC")
        df = pd.DataFrame(index=index)
        df.index.name = "time"
        df["pm25"] = pm.reindex(index)
        df["pm25_observed"] = df.pm25.notna().astype(float)
        era = pd.read_parquet(RAW / "weather" / f"era5_{name}.parquet").reindex(index)
        era.columns = [f"w_{c}" for c in era.columns]
        wd, ws = np.deg2rad(era.pop("w_wind_direction_10m")), era["w_wind_speed_10m"]
        era["w_u"], era["w_v"] = -ws * np.sin(wd), -ws * np.cos(wd)
        era["w_ventilation"] = era["w_boundary_layer_height"] * ws / 3.6
        df = df.join(era.interpolate(limit=3)).join(calendar(index))
        df["cams_pm25"] = np.nan
        df["split"] = assign_split(index)
        df.to_parquet(PROCESSED / f"city_{name}_hourly.parquet")
        t = df[df.split == "test"]
        print(f"{name}: test valid hours {int(t.pm25_observed.sum())}, mean {t.pm25.mean():.1f}, "
              f"hours>250 {(t.pm25 > 250).sum()}, QC removed {log['removed_share']:.1%}")


def evaluate(models=("gru", "lstm", "tcn", "transformer", "smogcast")):
    from src.features import build_problem, H
    from src.baselines import persistence, diurnal, climatology, lightgbm
    from src.models import build as build_model
    from src.train import Batcher, predict, to_frame
    from src.metrics import evaluate_frame

    base = build_problem(use_fire=False)
    t_tr, t_va = base.issue_times("train"), base.issue_times("val")
    rows = []
    probs = {c: build_problem(use_fire=False, table=f"city_{c}_hourly", stats_from=base) for c in CITIES}
    targets = [(p, p.issue_times("test"), "issued") for p in probs.values()]
    lgbm_frames = lightgbm(base, t_tr, t_va, targets, "noisy")
    for (city, p), lg in zip(probs.items(), lgbm_frames):
        t = p.issue_times("test")
        frames = {"persistence": persistence(p, t), "diurnal": diurnal(p, t),
                  "climatology_lahore": climatology(p, t, base), "lgbm": lg}
        B = Batcher(p, "cpu")
        for m in models:
            qs = []
            for ck in sorted((RESULTS / "checkpoints").glob(f"{m}__s*.pt")):
                kw = dict(pm_mu=base.mu["pm_log"], pm_sd=base.sd["pm_log"]) if m == "smogcast" else {}
                net = build_model(m, base.past.shape[1], len(base.fut_cols), H, **kw)
                net.load_state_dict(torch.load(ck, map_location="cpu"))
                qs.append(predict(net, B, t, "issued"))
            if qs:
                frames[m] = to_frame(p, t, np.mean(qs, 0))
        for name, fr in frames.items():
            fr.to_parquet(RESULTS / "preds" / f"{name}__xcity_{city}.parquet")
            for r in evaluate_frame(fr).to_dict("records"):
                rows.append({"city": city, "model": name, **r})
    out = pd.DataFrame(rows)
    pers = out[out.model == "persistence"].set_index(["city", "h"])["MAE"]
    out["skill_vs_persistence"] = 1 - out.MAE / out.set_index(["city", "h"]).index.map(pers)
    out.to_csv(RESULTS / "cross_city.csv", index=False)
    print(out.pivot_table(index=["city", "model"], columns="h", values="MAE").round(1))


def evaluate_regional(tags=("smogcast", "reg_ft_zeroshot", "reg_ft")):
    """Same zero-shot protocol for the regionally pretrained models (Islamabad, Peshawar and Karachi
    were excluded from pretraining, so this stays zero-shot) and for pooled LightGBM.
    Output: results/cross_city_regional.csv (the Part II file cross_city.csv is left untouched)."""
    from types import SimpleNamespace
    from src.features import build_problem, H
    from src.baselines import persistence, lightgbm
    from src.models import build as build_model
    from src.train import Batcher, predict, to_frame, load_sources
    from src.metrics import evaluate_frame

    base = build_problem(use_fire=False)
    t_tr, t_va = base.issue_times("train"), base.issue_times("val")
    probs = {c: build_problem(use_fire=False, table=f"city_{c}_hourly", stats_from=base) for c in CITIES}
    targets = [(p, p.issue_times("test"), "issued") for p in probs.values()]
    src = load_sources(-1, base, SimpleNamespace(no_weather=False, no_mask=False))
    pooled = lightgbm(base, t_tr, t_va, targets, "noisy", extra_train=[(p, p.issue_times("train")) for p in src])
    rows = []
    for (city, p), lg in zip(probs.items(), pooled):
        t = p.issue_times("test")
        frames = {"persistence": persistence(p, t), "lgbm_pooled": lg}
        B = Batcher(p, "cpu")
        for tag in tags:
            qs = []
            for ck in sorted((RESULTS / "checkpoints").glob(f"{tag}__s*.pt")):
                net = build_model("smogcast", base.past.shape[1], len(base.fut_cols), H,
                                  pm_mu=base.mu["pm_log"], pm_sd=base.sd["pm_log"])
                net.load_state_dict(torch.load(ck, map_location="cpu"))
                qs.append(predict(net, B, t, "issued"))
            if qs:
                frames[tag] = to_frame(p, t, np.mean(qs, 0))
        for name, fr in frames.items():
            fr.to_parquet(RESULTS / "preds" / f"{name}__xcity_{city}.parquet")
            for r in evaluate_frame(fr).to_dict("records"):
                rows.append({"city": city, "model": name, **r})
    out = pd.DataFrame(rows)
    pers = out[out.model == "persistence"].set_index(["city", "h"])["MAE"]
    out["skill_vs_persistence"] = 1 - out.MAE / out.set_index(["city", "h"]).index.map(pers)
    out.to_csv(RESULTS / "cross_city_regional.csv", index=False)
    print(out.pivot_table(index=["city", "model"], columns="h", values="MAE").round(1))


if __name__ == "__main__":
    {"fetch": fetch, "build": build, "eval": evaluate, "eval_regional": evaluate_regional}[sys.argv[1]]()
