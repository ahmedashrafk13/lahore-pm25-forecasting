# SmogCast — missingness-aware, uncertainty-calibrated PM2.5 forecasting for Lahore

CS 419 Deep Learning semester project (NUST SEECS, BSDS-2), topic DL-06.
Team: Ahmed Ashraf (532687), Zaid Abbasi (517866).

## Research question

> Does a deep forecaster that (i) explicitly models monitor outages, (ii) fuses real
> **issued** weather forecasts and (iii) an upwind crop-fire transport signal, trained with
> a quantile loss, produce more accurate and better-calibrated 6/12/24-h PM2.5 forecasts for
> Lahore than persistence, a gradient-boosted tree model and the CAMS physics forecast?
> Does the advantage hold on an unseen, record-breaking smog season (2024-25) and after the
> reference monitor is replaced by a calibrated low-cost sensor network (2025-26)?
> **Part III:** if the bottleneck is the handful of smog seasons in Lahore's record, does pretraining
> on 24 monitors from the same airshed fix it, and does it help the deep model more than the tree?

## Data (all public, provenance in `docs/DATASHEET.md`)

| Source | Use | Period |
|---|---|---|
| US Consulate Lahore BAM-1020 (OpenAQ 8664) | target | 2019-05 → 2025-03-04 |
| Clarity node (OpenAQ 1894641) | calibration bridge | 2023-11 → 2026-08 |
| AirGradient + Hawanama network (~80 nodes) | post-2025 target, live demo | 2025-05 → now |
| ERA5 (Open-Meteo archive) | past weather, oracle control | 2019 → now |
| Issued forecasts, day-1 lead (Open-Meteo previous-runs) | honest future weather | 2024-01 → now |
| CAMS global (Open-Meteo air-quality) | physics-model baseline | 2022-08 → now |
| NASA FIRMS VIIRS-SNPP | crop-fire transport feature | 2019 → now |
| 24 Indo-Gangetic Plain reference monitors (CPCB, US Embassy New Delhi; OpenAQ) | regional pretraining only | 2016 → 2023-06 |

Frozen chronological splits (`src/config.py`): train to 2023-06, val 2023-07 → 2024-06,
**test 2024-07 → 2025-03** (includes November 2024), test-2 2025-07 → 2026-06 (network).

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
echo OPENAQ_API_KEY=... > .env           # free key from explore.openaq.org
python -m src.fetch_openaq reference && python -m src.fetch_openaq network
python -m src.fetch_weather all
python -m src.network                    # calibrated network series
bash scripts/run_experiments.sh 0 1 2    # data -> baselines -> models -> ablations -> tables
python -m src.regional discover && python -m src.regional download   # Part III source sites
python -m src.regional weather && python -m src.regional build
bash scripts/stage4_regional.sh          # pretrain -> fine-tune, pooled, GRU, scaling curve, width
python -m src.baselines --pooled -1      # LightGBM on the same regional hours (+ --pooled-ft)
bash scripts/stage4_after.sh             # blends, leaderboards, regional error analysis, cross-city
python -m src.fetch_metar && python -m src.visibility_check   # airport visibility check
python -m src.airport_log                # published airport observations vs measured and forecast PM2.5
```

## Layout

```
src/config.py         paths, splits, horizons (frozen)
src/fetch_*.py        downloaders (raw data is not committed; scripts rebuild it)
src/build_dataset.py  QC + synchronisation + features + audit
src/network.py        low-cost network calibration chain
src/regional.py       Part III: regional monitor selection, download, site tables (leakage-cut at 2023-06-30)
src/regional_report.py  Part III summaries, scaling curve and site map
src/features.py       shared problem definition (identical for every model)
src/baselines.py      persistence, diurnal, climatology, LightGBM, CAMS (+MOS)
src/models.py         LSTM, GRU, TCN, Transformer, SmogCast (proposed)
src/train.py          training/eval of one configuration (ablation switches)
src/evaluate.py       leaderboards, bootstrap CIs, Diebold-Mariano tests
src/visibility_check.py  airport visibility vs PM2.5 (independent calibration check)
app/                  live dashboard (/) and PIN-protected observation form (/log)
docs/ARCHITECTURE.md  maths and design justification
```

## Headline results (3-seed ensembles, MAE µg/m³ at +6 / +12 / +24 h)

| System | Test 2024-25 (reference) | Test-2 2025-26 (network) |
|---|---|---|
| Persistence | 68.6 / 83.3 / 62.7 | 39.7 / 49.5 / 25.9 |
| LightGBM | 45.0 / 48.9 / 51.5 | 20.5 / 24.1 / 25.6 |
| SmogCast (Lahore only) | 44.3 / 50.0 / 52.9 | 24.4 / 28.9 / 28.3 |
| SmogCast-R (regional pretrain → fine-tune) | 44.5 / 49.7 / 53.7 | 21.3 / 24.1 / 24.4 |
| **SmogCast-R + LightGBM blend** (final; weights chosen on validation) | **43.7 / 48.0 / 51.1** | **20.0 / 23.1 / 24.4** |

The final blend is significantly better than LightGBM (Diebold–Mariano, p < 0.05) at +6 and +12 h on
2024-25 and at every lead on 2025-26. Regional pretraining does **not** fix onset timing or the
record-extreme under-prediction; it fixes robustness to the 2025-26 level shift and zero-shot
transfer (Karachi +24 h: 44.1 → 24.1). Full analysis: final report, Sections 5–8.
The blend does not have the lowest MAE at every lead: pooled LightGBM is significantly better at
+24 h on 2025-26 (22.7), and a wider pretrained SmogCast (width 128) is better on 2024-25 but tied
on validation, so the validation-only selection rule keeps the blend.

## AI assistance

AI coding tools were used, as the course allows. Every component was reviewed, run and
verified by the team. See the report for the disclosure.
