#!/usr/bin/env bash
# Part II, A4: rebuild the tables with FIRMS fire features, then SmogCast x3 seeds + LightGBM with fires.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
[ -f data/raw/weather/firms_viirs.parquet ] || { echo "run: python -m src.fetch_weather fires"; exit 1; }
$PY -c "import src.build_dataset as b; b.main(); b.build_network_table()" 2>&1 | grep -E "network table|WARNING" 
hp() { $PY -c "import json;c=json.load(open('configs/best_hparams.json'))['$1'];print(f\"--lr {c['lr']} --dropout {c['dropout']} --wd {c['wd']}\")"; }
for s in 0 1 2; do
  [ -f results/runs/abl_A4_fire__s${s}.json ] && continue
  $PY -m src.train --model smogcast --seed $s --tag abl_A4_fire $(hp smogcast) --fire 2>&1 | grep -E "TEST h=|Traceback|Error" | sed "s/^/[A4 s$s] /"
done
$PY -m src.baselines --splits val,test --fire 2>&1 | grep -vi warn
echo "FIRE DONE"
