#!/usr/bin/env bash
# Part II, A8: add the Indian Punjab upwind monitors (SmogCast x3 seeds and LightGBM).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
hp() { $PY -c "import json;c=json.load(open('configs/best_hparams.json'))['$1'];print(f\"--lr {c['lr']} --dropout {c['dropout']} --wd {c['wd']}\")"; }
for s in 0 1 2; do
  [ -f results/runs/abl_A8_upwind__s${s}.json ] && continue
  $PY -m src.train --model smogcast --seed $s --tag abl_A8_upwind $(hp smogcast) --upwind 2>&1 | grep -E "TEST h=|Traceback|Error" | sed "s/^/[A8 s$s] /"
done
$PY -m src.baselines --splits val,test --upwind 2>&1 | grep -vi warn
echo "UPWIND DONE"
