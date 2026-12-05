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

## 4b. Part II questions (final results; numbers are in the final report)
* **"Your model doesn't beat LightGBM. Why is that not a failure?"** Because the comparison is
  fair: same inputs, same issue times, honest weather, and LightGBM was tuned too. The DM test says
  SmogCast and LightGBM are statistically tied. Many papers only beat persistence. We show
  *which* parts of the deep model earn their place (A2, A3, A7), and that SmogCast transfers
  better to Islamabad and Peshawar than the tree model, which memorises Lahore's levels.
* **"How was the blend weight chosen? Isn't that test-set tuning?"** No: w per lead is chosen on
  the *validation* season from {0, 0.1, …, 1}, then frozen (`src/blend.py`,
  `results/blend_smogcast_lgbm_weights.json`). Quantile averaging keeps q05 ≤ q50 ≤ q95. Caveat:
  both members also used validation for early stopping, so validation is slightly optimistic.
* **"Why is persistence so hard to beat at +24 h in 2025-26?"** The target is a median of ~20
  sensors, which is much smoother than one monitor (`results/domain_shift_target.csv`: smaller
  hour-to-hour changes, higher 24-h autocorrelation). Smoother series favour "no change". The
  season was also cleaner, and the frozen models over-predict it (`domain_shift_bias.csv`).
* **"The Indian monitors should help. Why didn't they (A8)?"** (1) The public archive has no
  data for 2023–24, so the model saw them only in 2019–22 training and never in validation.
  (2) Even when present, their correlation with Lahore 24 h later (≈ 0.63) is far below Lahore's
  own persistence (≈ 0.86), so they add little new information. A negative result, explained.
* **"Fire features (A4)?"** Upwind-weighted fire radiative power, 48 h sum, lagged 3 h for
  satellite latency, multiplied by cos(wind direction − bearing to the source region). Know the
  result from the report and the reason (few complete burning seasons, 2026 fire file missing).
* **"What is the observation log for?"** A human ground truth: does what we see and smell agree
  with the calibrated sensors, and did the forecast issued ≥ 6 h earlier call it?
  (`docs/OBSERVATION_LOG.md`, `src/obs_log.py`). Every entry is real; never back-fill it.
* **"How do you know entries were not made up afterwards?"** They go through the phone form at
  `/log` on the dashboard. The server sets the time (only "observed up to 2 h ago" is allowed)
  and stores `logged_at_utc`, the moment of submission. Show a row and its two timestamps.
* **"Is the calibrated network level right?"** Independent check with airport visibility
  (`src/visibility_check.py`): in dry winter hours, a log PM2.5 vs log extinction fit on the
  reference winters predicts the network winter with the offset in Section 8.2. Compare it with
  the year-to-year spread of the reference monitor itself. Caveat: humidity and aerosol type also
  change visibility, so it is a consistency check, not a second calibration.
* **"Why not feed visibility to the model?"** It would work as an input (it is observed live),
  but we kept it out on purpose so it stays an independent check. A natural next step.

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
| Add fire or upwind inputs | `--fire` / `--upwind` on `src.train` (and on `src.baselines` for LightGBM) |
| Re-blend two models | `python -m src.blend --a gru --b lgbm` then `python -m src.evaluate --split test` |
| Rebuild the final report | `python reports/build_final_report.py` (all numbers come from `results/`) |

## 6. Honest weaknesses (say them before the examiner does)
* One reference monitor, so this is a point forecast, not a city map.
* Only two complete November smog peaks in training (Nov 2021 and Nov–Dec 2022 are missing), so
  models under-predict the most extreme hours. The failure analysis shows it, and Part II tests fixes.
* Issued-forecast archives start in 2024, so training uses simulated forecast error.
* Low-cost network calibration has residual error (holdout MAE ≈ 14 µg/m³).

## 7. Who presents what (suggested split; both must still know everything)
* Student A: data curation, leakage controls, calibration chain, baselines, live system.
* Student B: architectures, loss, ablations, failure analysis, cross-city generalisation.
