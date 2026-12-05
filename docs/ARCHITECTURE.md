# Architecture and loss — design justification

## 1. Problem

At issue time *t* we forecast PM2.5 for leads *k = 1…24 h* and report *k ∈ {6, 12, 24}*.

Inputs are restricted to what is **known at time t**:

| Input | Window | Known at *t*? |
|---|---|---|
| PM2.5 (consulate BAM), carried forward + mask + gap length | t−71 … t | yes |
| Past weather (ERA5) | t−71 … t | yes (in live use: analysis/forecast fields) |
| Upwind fire radiative power (FIRMS VIIRS), lagged 3 h | t−71 … t | yes (NRT latency 3 h) |
| Weather **forecast** for t+1 … t+24 | future | yes — real issued forecasts on the test season |
| Calendar (hour, day of year, weekend) | both | yes |

The target is `log1p(PM2.5)`. Lahore PM2.5 spans 5–1,000 µg/m³; in log space the error
scale is roughly proportional (a 20 µg/m³ miss at 40 matters more than at 600), and
quantiles survive the monotone transform (`Q_τ(exp Y) = exp Q_τ(Y)`), so quantile forecasts
made in log space map exactly back to µg/m³.

## 2. Shared output head (identical for every neural model)

`QuantileHead` predicts *(q₀.₀₅, q₀.₅, q₀.₉₅)* per lead:

```
q50 = f₁(z),   q05 = q50 − softplus(f₀(z)),   q95 = q50 + softplus(f₂(z))
```

Non-crossing holds by construction. Using the same head and decoder for all models means
any difference between LSTM / GRU / TCN / Transformer / SmogCast comes from the **encoder**.

## 3. Proposed model: SmogCast

1. **GRU-D style encoder (missingness-aware).** The consulate series has outages (2019 and
   2022 each miss about a third of hours). With δ = log(1 + hours since last real observation)
   and mask *m*:

   ```
   γ_x = exp(−relu(w_x·δ + b_x))          x̂ = m·x + (1−m)·γ_x·x_last   (x_mean = 0 after scaling)
   γ_h = exp(−relu(W_h·δ + b_h))          h ← γ_h ⊙ h,   then  h = GRUCell([x̂, m, rest], h)
   ```

   When there is no gap (δ = 0, m = 1), it reduces to a standard GRU. As a gap grows, a stale
   carried-forward value is trusted less, and the memory relaxes toward an uninformed state.
   *Ablation A2* removes this (plain GRU on LOCF values without mask/δ).

2. **Cross-attention decoder.** Each future hour builds a query from its forecast weather
   plus a lead embedding, and attends over the 72 encoded past hours. Intuition: "find the
   recent hours whose meteorology (shallow boundary layer, calm wind) looks like the coming
   night". The attention weights are inspected in the error analysis.

3. **Persistence-residual output.** `q(t+k) = y_last + g(·)`. Persistence is a very strong
   baseline at short leads. The network therefore only has to learn the *change*, and with
   `g = 0` it reproduces persistence exactly. *Ablation A7* removes the residual.

## 4. Loss

Pinball (quantile) loss, averaged over the 3 quantiles and 24 leads, and **masked** so that
hours with no real observation never act as targets:

```
L = Σ_{i,k,τ} m_{i,k} · max(τ·(y−q_τ), (τ−1)·(y−q_τ)) / Σ m_{i,k}
```

* τ = 0.5 gives the median: MAE-optimal and robust to the heavy right tail.
* τ = 0.05 / 0.95 give a 90% prediction interval, scored by coverage (PICP) and interval score.
* *Ablation A3* compares MSE (mean; sensitive to spikes) and Huber (δ = 0.5 in log space).

## 5. Honest future weather

ERA5 reanalysis is *not* known at issue time, so using it for t+1…t+24 leaks information.
Real issued forecasts (day-1 lead) are archived only from 2024-01-19. That is enough for
the whole test season, but not for training. The approach:

* **Train** on ERA5 plus Gaussian noise. The noise std per variable equals the measured
  std of (issued − ERA5) on the validation period. Fresh noise is drawn every batch.
* **Test** on the real issued forecasts.
* Controls: oracle ERA5 at test time (upper bound), and clean-ERA5 training (train/test
  mismatch). Together these measure the "oracle gap" (*Ablation A6*).

Boundary-layer height is not archived in issued forecasts. It is therefore used as a **past**
input only, for every model, so the variants stay comparable.

## 6. Fire-transport feature

For source region *R* with bearing *b_R* from Lahore:

```
F_R(t) = log(1 + FRP_R(t−48h…t−3h) · max(0, cos(θ̄₂₄(t) − b_R)))
```

θ̄₂₄ is the 24-h vector-mean wind direction (FROM) at Lahore. The cosine is 1 when air
arrives from the fire region and 0 when it blows away. Indian Punjab/Haryana lies to the
south-east of Lahore (bearing computed in `results/data_audit.json`). Whether this
physically motivated feature actually helps is an empirical question, tested by
*Ablation A4*, which removes it.

## 7. Baselines (all on identical issue times and targets)

persistence · same-hour-yesterday · climatology (month × hour) · LightGBM quantile
(the strong non-neural baseline, same inputs, flattened) · CAMS global physics forecast
(raw and with log-linear MOS correction fitted on validation only).
