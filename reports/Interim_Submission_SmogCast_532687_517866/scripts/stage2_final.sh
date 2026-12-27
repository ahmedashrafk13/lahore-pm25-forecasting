#!/usr/bin/env bash
# Stage 2: tuned architectures x 3 seeds, then one-factor-at-a-time ablations of SmogCast.
# Hyper-parameters come from configs/best_hparams.json (validation-selected).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
hp() { $PY -c "import json;c=json.load(open('configs/best_hparams.json'))['$1'];print(f\"--lr {c['lr']} --dropout {c['dropout']} --wd {c['wd']}\")"; }
run() {  # tag, model, extra args...
  local tag=$1 m=$2; shift 2
  for s in 0 1 2; do
    [ -f results/runs/${tag}__s${s}.json ] && continue
    $PY -m src.train --model $m --seed $s --tag $tag $(hp $m) "$@" 2>&1 | grep -E "TEST h=24|Traceback|Error" | sed "s/^/[$tag s$s] /"
  done
}
for m in gru lstm tcn transformer smogcast; do run $m $m --no-fire; done
run abl_A1_no_weather     smogcast --no-fire --no-weather
run abl_A2_no_missingness smogcast --no-fire --no-mask
run abl_A3_mse_loss       smogcast --no-fire --loss mse
run abl_A3_huber_loss     smogcast --no-fire --loss huber
run abl_A6_clean_train    smogcast --no-fire --train-weather oracle
run abl_A6_oracle_test    smogcast --no-fire --test-weather oracle
run abl_A7_no_residual    smogcast --no-fire --no-residual
run imp_tail_weight2      smogcast --no-fire --tail-weight 2
run imp_winter_oversample smogcast --no-fire --winter-oversample 1
echo "STAGE2 DONE"
