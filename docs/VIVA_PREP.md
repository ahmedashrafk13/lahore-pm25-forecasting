# Viva preparation — SmogCast (both students must be able to answer every item)

The rubric's top band for the viva says the student "independently explains and modifies the
architecture". The examiner will also set a "live diagnostic task". Practise every section
below *without notes*, and do every modification in §5 at least once on your own laptop.

## 1. Thirty-second pitch
Lahore's reference monitor stopped in March 2025, and short-term smog warnings matter for school
closures. We forecast PM2.5 6, 12 and 24 h ahead. We use only information available when the
forecast is made: real issued weather forecasts, not reanalysis. Our model handles monitor
outages explicitly and outputs a 90% interval. We tested it on an unseen record season (2024-25),
on a different sensor network (2025-26) and on three other cities, and it runs live today.

## 2. Data questions
* **Why chronological splits by season?** Hourly PM2.5 is strongly autocorrelated. A random
  split puts hour t in training and hour t+1 in test, which leaks. Whole seasons also test
  generalisation to a new year's weather and emissions.
* **Why is ERA5 "leakage" for future weather?** ERA5 is reanalysis: it is built *after the fact*
  from observations. At 18:00 today, nobody knows tomorrow's real wind. We use forecasts issued
  ~24–48 h earlier. The gap between the two (Ablation A6) is the "oracle gap".
* **How did you clean the data?** Removed −999 codes, values > 1,500, stuck sensors (≥ 6 identical
  hours) and isolated spikes. 18.6% of raw hours removed, every rule counted in `data_audit.json`.
* **How did you calibrate low-cost sensors?** Two links, each fitted on an overlap period and
  checked on a later period: Clarity → BAM, then network median → calibrated Clarity. The model is
  log-linear in the sensor value with RH, RH² and temperature, because optical sensors count
  water-swollen particles as bigger.
* **What is your original data contribution?** A leakage-audited, synchronised hourly dataset:
  reference PM2.5, ERA5, issued forecasts, CAMS, an upwind fire feature and event flags. Plus a
  validated calibration chain that extends the series past the consulate shutdown.

## 3. Architecture questions (derive on the whiteboard)
* **GRU equations.** z = σ(W_z[x,h]), r = σ(W_r[x,h]), h̃ = tanh(W[x, r⊙h]),
  h' = (1−z)⊙h + z⊙h̃. Know why gating fixes vanishing gradients (an additive path through 1−z).
* **GRU-D decay.** γ = exp(−relu(wδ + b)). With δ = 0 → γ = 1 (plain GRU). A large gap pulls a
  stale input toward the mean and shrinks memory. Why exp(−relu(·))? It stays in (0, 1], is
  monotone decreasing in δ, and the relu means short gaps can be learned to have no effect.
* **Cross-attention.** Q from future-hour features, K and V from encoder states:
  softmax(QKᵀ/√d)V. Why √d? It keeps the dot-product variance at about 1, so softmax doesn't saturate.
* **Persistence residual.** Output = y_last + g(·). If g = 0 it *is* persistence, so the network
  learns the correction. Ablation A7 measures its value.
* **Non-crossing quantiles.** q05 = q50 − softplus(a), q95 = q50 + softplus(b) > q50 always.
* **Why log1p target?** The error is roughly multiplicative and the right tail is heavy. Quantiles
  are invariant under monotone transforms, so exp(q_τ(log y)) = q_τ(y) exactly. (The *mean* is
  not invariant: Jensen's inequality.)
* **Pinball loss.** ρ_τ(u) = max(τu, (τ−1)u). Its minimiser is the τ-quantile. Be ready to show
  this: the derivative is −τ for u > 0 and 1−τ for u < 0, so at the optimum P(Y < q) = τ.
* **Why the same decoder and head for every model?** So that a comparison isolates the encoder
  (a controlled experiment).

## 4. Evaluation questions
* **MAE vs RMSE.** RMSE punishes large errors more. Lahore's extremes make RMSE noisy. We report both.
* **Skill score.** 1 − MAE_model / MAE_persistence. Positive means better than "no change".
* **Why does 24 h persistence beat 6 h persistence?** The strong diurnal cycle: same hour
  yesterday shares the boundary-layer phase.
* **Diebold–Mariano.** Tests whether the mean loss difference d̄ is zero, with HAC variance
  because forecast errors at lead h are autocorrelated up to h−1.
* **Bootstrap CI.** Resample whole days (block bootstrap), because hours within a day are correlated.
* **Interval coverage.** A 90% interval should contain the truth about 90% of the time (PICP).
  Report width too, since a huge interval trivially covers.

## 5. Live modifications you must be able to make (commands)
| Task | How |
|---|---|
| Change lookback 72 → 48 h | `LOOKBACK` in `src/config.py`, re-run `src.train` |
| Remove weather | `python -m src.train --model smogcast --no-weather --tag try` |
| Swap pinball for MSE | `--loss mse` (intervals then meaningless; explain why) |
| Make the model wider / more regularised | `--d 128 --dropout 0.2 --wd 1e-2` |
| Turn off gap modelling | `--no-mask` (GRU-D falls back to a plain GRU) |
| Add a new input feature | add a column in `build_dataset.py`, include it in `features.build_problem` |
| Explain one bad forecast | `python -m src.error_analysis` → worst days table; plot that day |
| Change the extreme threshold | `EXTREME_THRESHOLD` in `src/config.py` |

## 6. Honest weaknesses (say them before the examiner does)
* One reference monitor, so this is a point forecast, not a city map.
* Only two complete November smog peaks in training (Nov 2021 and Nov–Dec 2022 are missing), so
  models under-predict the most extreme hours. The failure analysis shows it, and Part II tests fixes.
* Issued-forecast archives start in 2024, so training uses simulated forecast error.
* Low-cost network calibration has residual error (holdout MAE ≈ 14 µg/m³).

## 7. Who presents what (suggested split; both must still know everything)
* Student A: data curation, leakage controls, calibration chain, baselines, live system.
* Student B: architectures, loss, ablations, failure analysis, cross-city generalisation.
