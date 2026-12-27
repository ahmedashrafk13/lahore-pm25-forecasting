# SmogCast — missingness-aware, uncertainty-calibrated PM2.5 forecasting for Lahore

CS 419 Deep Learning semester project (NUST SEECS, BSDS-2), topic DL-06.
Team: Ahmed Ashraf (532687), Zaid Abbasi (517866).

## Research question

> Does a deep forecaster that (i) explicitly models monitor outages, (ii) fuses real
> **issued** weather forecasts and (iii) an upwind crop-fire transport signal *(planned: ablation A4,
> Part II; all interim results are run without it, `--no-fire`)*, trained with
> a quantile loss, produce more accurate and better-calibrated 6/12/24-h PM2.5 forecasts for
> Lahore than persistence, a gradient-boosted tree model and the CAMS physics forecast?
> Does the advantage hold on an unseen, record-breaking smog season (2024-25) and after the
> reference monitor is replaced by a calibrated low-cost sensor network (2025-26)?

## Data (all public, provenance in `docs/DATASHEET.md`)

| Source | Use | Period |
|---|---|---|
| US Consulate Lahore BAM-1020 (OpenAQ 8664) | target | 2019-05 → 2025-03-04 |
| Clarity node (OpenAQ 1894641) | calibration bridge | 2023-11 → 2026-08 |
| AirGradient + Hawanama network (70 sensors downloaded, 68 kept after QC) | post-2025 target, live demo | 2025-05 → now |
| ERA5 (Open-Meteo archive) | past weather, oracle control | 2019 → now |
| Issued forecasts, day-1 lead (Open-Meteo previous-runs) | honest future weather | 2024-01 → now |
| CAMS global (Open-Meteo air-quality) | physics-model baseline | 2022-08 → now |
| NASA FIRMS VIIRS-SNPP | crop-fire transport feature (planned, A4 in Part II) | 2019 → now |

Frozen chronological splits (`src/config.py`): train to 2023-06 (nominal start 2019-01-01; first
reference observation 2019-05-22), val 2023-07 → 2024-06,
**test 2024-07 → 2025-03** (includes November 2024), test-2 2025-07 → 2026-06 (network).

## Reproduce

Raw data are not shipped (size and licence terms); the downloaders below rebuild them from the
public APIs, and `python -m src.build_dataset` regenerates `data/processed/`. The processed
files shipped here are the exact frozen v1 dataset; their SHA-256 is in `results/data_audit.json`.

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
echo OPENAQ_API_KEY=... > .env           # free key from explore.openaq.org
python -m src.fetch_openaq reference && python -m src.fetch_openaq network
python -m src.fetch_weather all
python -m src.network                    # calibrated network series
bash scripts/run_experiments.sh 0 1 2    # data -> baselines -> models -> ablations -> tables
```

## Layout

```
src/config.py         paths, splits, horizons (frozen)
src/fetch_*.py        downloaders (raw data is not committed; scripts rebuild it)
src/build_dataset.py  QC + synchronisation + features + audit
src/network.py        low-cost network calibration chain
src/features.py       shared problem definition (identical for every model)
src/baselines.py      persistence, diurnal, climatology, LightGBM, CAMS (+MOS)
src/models.py         LSTM, GRU, TCN, Transformer, SmogCast (proposed)
src/train.py          training/eval of one configuration (ablation switches)
src/evaluate.py       leaderboards, bootstrap CIs, Diebold-Mariano tests
docs/ARCHITECTURE.md  maths and design justification
```

## AI assistance

AI coding tools were used, as the course allows. Every component was reviewed, run and
verified by the team. See the report for the disclosure.
