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
* **"Where is your local observation log?"** We do not live in Lahore, so we made no first-hand
  observations and say so in Section 9.1. We use the latest published report in each hour from Lahore airport
  since 1 Dec instead (`src/airport_log.py`, `data/local_log/airport_observations.csv`), set beside
  the measured PM2.5 and the forecast issued ≥ 6 h earlier.
* **"What does it lack?"** Smoke smell and visible burning, and it covers one site. Fog also lowers
  visibility without adding PM2.5. A phone form for first-hand entries exists (`/log`) but is unused.
* **"Is the calibrated network level right?"** Independent check with airport visibility
  (`src/visibility_check.py`): in dry winter hours, a log PM2.5 vs log extinction fit on the
  reference winters predicts the network winter with the offset in Section 9.2. Compare it with
  the year-to-year spread of the reference monitor itself. Caveat: humidity and aerosol type also
  change visibility, so it is a consistency check, not a second calibration.
* **"Why not feed visibility to the model?"** It would work as an input (it is observed live),
  but we kept it out on purpose so it stays an independent check. A natural next step.

## 4c. Part III questions: regional pretraining (Section 8 of the final report)
* **"What did you do in Part III, in one sentence?"** Our failure analysis said the model sees too
  few smog seasons, so we pretrained SmogCast on 24 reference monitors from the same airshed
  (Indian Punjab, Haryana, Delhi, western UP, northern Rajasthan) and fine-tuned it on Lahore.
* **"Isn't that leakage?"** No. Every regional hour ends on 2023-06-30, the end of Lahore's
  *training* period, so nothing overlaps validation or the two test seasons. Islamabad, Peshawar and
  Karachi were excluded so the cross-city test stays zero-shot. The selection rule (coverage,
  de-duplication within 5 km, at most 4 per metro, within 800 km) was fixed before any model was
  trained and is saved in `results/regional_sites.json`.
* **"Why normalise every site with Lahore's statistics?"** So that one network sees all sites in the
  same units, and the persistence residual (last value + change) means the same thing everywhere.
  Per-site normalisation would hide level differences the model must learn anyway at fine-tuning.
* **"Did it work?"** Be precise:
  - Pretrained only, no Lahore data: worse than Lahore-only (55.9 vs 52.9 at +24 h, 2024-25). The
    source sites are cleaner, so it under-predicts Lahore.
  - Pretrain → fine-tune (SmogCast-R): validation better at +6/+12 h (significant); 2024-25
    unchanged (no lead significant); 2025-26 much better (28.3 → 24.4 at +24 h, p < 0.001 at
    every lead).
  - Cross-city zero-shot: Karachi 44.1 → 24.1 at +24 h (the Part II failure largely disappears),
    Peshawar 34.0 → 32.2, Islamabad 21.8 → 20.5.
  - Final system = SmogCast-R + LightGBM blend, weights chosen on validation (where it is the best
    system at every lead). It beats LightGBM significantly at +6/+12 h on 2024-25 and at all
    leads on 2025-26.
* **"So why did 2025-26 improve but not 2024-25?"** 2025-26 is a level shift (new sensor network,
  cleaner season). The gains are in exactly the regimes where the Lahore-only GRU-D failed under
  that shift: first hours after an outage (59 → 43), stagnation (37 → 32), rapid clearing
  (97 → 87). Seeing 24 sites with different levels and outage patterns makes the model less tied to
  Lahore's 2019–23 mean, which is what the GRU-D decay pulls toward during gaps. 2024-25 is the
  *same* monitor as training with a record November, so there is no shift for robustness to fix.
* **"What did it NOT fix?"** Onset timing: the best-aligning lag at +24 h is still ~24 h for every
  model. And extremes above 250 got worse (MAE 114 → 128): the cleaner source sites pull the level
  down. Next step: a site embedding or similarity weighting so the model knows it is Lahore.
* **"Is this just more data? Trees get more data too."** We gave LightGBM exactly the same regional
  hours two ways (pooled; and boosted on the sites then boosted on Lahore). Relative to its own
  Lahore-only version the deep model gains more (best +24 h gain: neural +1.1 / +4.7, trees
  −1.0 / +2.9 µg/m³ on 2024-25 / 2025-26), but pooled LightGBM is still the best *single* model on 2025-26 at
  +24 h (22.7). Say both. Why fine-tuning suits networks: every weight moves a little; in a tree
  ensemble the old trees are frozen and new trees can only add corrections.
* **"Why pretrain then fine-tune instead of training once on everything?"** We tried both
  (`reg_ft` vs `reg_joint`). Honest answer: validation and test disagree. On validation, fine-tuning
  is significantly better at every lead (+24 h: 45.2 vs 46.2). On both test seasons the pooled model
  is ahead at every lead (+24 h: 51.9 vs 53.7 and 23.6 vs 24.4) but never significantly. We fixed
  "choose on validation" before seeing any test result, so the final system keeps fine-tuning, and
  we report the pooled model rather than switching after the fact. Plausible reason: the validation
  winter is the same monitor with no record episode or sensor change (suits specialisation); both
  test seasons are unusual (suits keeping regional diversity). Pooled SmogCast is also the only
  single neural model that beats LightGBM significantly anywhere (+24 h on 2025-26, p 0.037).
* **"Does it work for other architectures?"** Partly. For the plain GRU, pretraining makes 2025-26
  significantly better (+24 h 25.6 → 23.7) but validation and 2024-25 significantly worse (52.8 →
  55.1). The level-shift robustness transfers; holding accuracy on the original monitor needs
  SmogCast's structure (GRU-D gaps, forecast attention, persistence residual).
* **"How much regional data do you need?"** The scaling curve (Section 8 figure, 0/4/8/16/24 sites
  nearest first). On 2025-26 at +24 h even 4 sites help the network (28.3 → 25.8) while the same 4
  hurt LightGBM (25.6 → 27.9); trees first gain at 8 sites. On 2024-25 the network stays within
  52.0–53.7 at every site count: no trend, matching the null result there. Don't read the 8-site
  dip on 2024-25 as "8 is optimal": we did not select site count on validation, and seed s.d. there is ~1.
* **"Is your final system the best model?"** Not at every lead, and say so. It is the system our
  validation-only rule picks, and it is significantly better than LightGBM at +6/+12 h on 2024-25
  and at every lead on 2025-26. Other models have lower MAE at some leads (width-128 SmogCast-R,
  pooled SmogCast, pooled LightGBM, pretrained GRU), but only one difference is significant:
  pooled LightGBM at +24 h on 2025-26 (22.7 vs 24.4). A blend with pooled LightGBM would have done
  better on 2025-26 but worse on validation, so the rule rejects it.
* **"Did a bigger network help?"** With regional pretraining, yes on test: width 128 is significantly
  better than width 64 at every lead on 2024-25 (+24 h 53.7 → 52.0) and beats LightGBM significantly
  at +6 h on 2024-25 and +24 h on 2025-26. With Lahore alone, wider did not help (Section 6), so
  16× more data is what makes capacity pay. But on validation the two widths tie, so the rule does
  not pick it. Together with pooled training, that is the second time validation (a training-like
  winter) understates the regional gain: a real limitation of a single validation season.
* **"Why batch 1,024 and lr × 2 for pretraining?"** Speed: the GRU-D cell loops over 72 hours in
  Python, so one step costs about the same at any batch size (GPU ~25% busy). Larger batches with
  the square-root learning-rate rule cut an epoch from 287 s to 81 s. Fixed before any result.
* **"Why is the blend allowed? Isn't it tuned on test?"** Weights per lead from {0, 0.1, …, 1}
  minimise *validation* MAE (`results/blend_reg_ft_lgbm_weights.json`). A blend with pooled
  LightGBM would have scored better on 2025-26 but worse on validation, so by our rule it is not
  chosen. That is the rule working as intended.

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
| Pretrain on K regional sites, then fine-tune | `python -m src.train --model smogcast --pretrain-sites K --tag try_K` |
| Train once on everything pooled | `--pretrain-sites -1 --pretrain-mode joint` |
| Same data for LightGBM | `python -m src.baselines --pooled -1` (add `--pooled-ft` to boost on sites, then Lahore) |
| Change which sites count as "regional" | edit `MAX_KM` / `MIN_WINTER_DAYS` in `src/regional.py`, then `python -m src.regional select` |

## 6. Honest weaknesses (say them before the examiner does)
* One reference monitor, so this is a point forecast, not a city map.
* Only two complete November smog peaks in training (Nov 2021 and Nov–Dec 2022 are missing), so
  models under-predict the most extreme hours. The failure analysis shows it, and Part II tests fixes.
  Part III adds 24 regional monitors: robustness and cross-city transfer improve, but extremes and
  onset timing do not. Pretraining is not a cure for missing *inputs* (boundary-layer forecasts).
* Issued-forecast archives start in 2024, so training uses simulated forecast error.
* Low-cost network calibration has residual error (holdout MAE ≈ 14 µg/m³).

## 7. Who presents what (suggested split; both must still know everything)
* Student A: data curation, leakage controls, calibration chain, baselines, live system.
* Student B: architectures, loss, ablations, failure analysis, cross-city generalisation.
