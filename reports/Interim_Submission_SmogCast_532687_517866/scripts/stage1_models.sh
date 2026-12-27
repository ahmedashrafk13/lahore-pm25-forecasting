#!/usr/bin/env bash
# Stage 1 (interim): architecture comparison, no fire features, 3 seeds.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for s in 0 1 2; do
  for m in gru lstm smogcast transformer tcn; do
    if [ -f results/runs/${m}__s${s}.json ]; then continue; fi
    .venv/Scripts/python -m src.train --model $m --seed $s --no-fire 2>&1 | grep -E "TEST|Traceback|Error" | sed "s/^/[$m s$s] /"
  done
done
echo "STAGE1 DONE"
