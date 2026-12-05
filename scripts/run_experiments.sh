#!/usr/bin/env bash
# Full, pre-registered experiment grid. Every run is deterministic given its seed.
# Usage: bash scripts/run_experiments.sh [seeds...]   (default seeds: 0 1 2)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
SEEDS=${@:-0 1 2}

# 0. data
$PY -m src.build_dataset
$PY -m src.baselines

# 1. model comparison (same inputs, same head, same loss)
for s in $SEEDS; do
  for m in lstm gru tcn transformer smogcast; do
    $PY -m src.train --model $m --seed $s
  done
done

# 2. controlled ablations on the proposed model (one factor removed at a time)
for s in $SEEDS; do
  $PY -m src.train --model smogcast --seed $s --no-weather   --tag abl_A1_no_weather
  $PY -m src.train --model smogcast --seed $s --no-mask      --tag abl_A2_no_missingness
  $PY -m src.train --model smogcast --seed $s --loss mse     --tag abl_A3_mse_loss
  $PY -m src.train --model smogcast --seed $s --loss huber   --tag abl_A3_huber_loss
  $PY -m src.train --model smogcast --seed $s --no-fire      --tag abl_A4_no_fire
  $PY -m src.train --model smogcast --seed $s --train-weather oracle --tag abl_A6_clean_train
  $PY -m src.train --model smogcast --seed $s --test-weather oracle  --tag abl_A6_oracle_test
  $PY -m src.train --model smogcast --seed $s --no-residual  --tag abl_A7_no_residual
done

$PY -m src.evaluate --split val
$PY -m src.evaluate --split test
