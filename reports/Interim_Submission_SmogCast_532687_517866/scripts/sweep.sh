#!/usr/bin/env bash
# Equal-budget hyper-parameter sweep (seed 0, validation season only). 8 configs per architecture.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for m in gru lstm tcn transformer smogcast; do
  for lr in 3e-4 1e-3; do for dr in 0.1 0.3; do for wd in 1e-4 1e-2; do
    tag=sweep_${m}_lr${lr}_dr${dr}_wd${wd}
    [ -f results/runs/${tag}__s0.json ] && continue
    .venv/Scripts/python -m src.train --model $m --no-fire --sweep --lr $lr --dropout $dr --wd $wd --tag $tag 2>&1 \
      | grep -E "VAL h=24|Traceback|Error" | sed "s/^/[$tag] /"
  done; done; done
done
echo "SWEEP DONE"
