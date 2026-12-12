#!/usr/bin/env bash
# Stage 4 (Part III): regional pretraining. Answers the Part II failure analysis ("only two complete
# Novembers in training") with more smog seasons from the same airshed. All regional data ends at
# Lahore's training cutoff (2023-06-30); see src/regional.py for the frozen site-selection rule.
#   P1  reg_ft        SmogCast pretrained on all regional sites, fine-tuned on Lahore   (+ reg_ft_zeroshot)
#   P2  reg_joint     SmogCast trained once on regional sites + Lahore pooled
#   P3  reg_ft_gru    the same recipe for the plain GRU (is the gain specific to SmogCast?)
#   P4  reg_ft_nK     data-scaling curve: the K nearest sites (K = 4, 8, 16)
#   P5  reg_ft_d128   wider SmogCast (more data may support more capacity)
# Hyper-parameters are the validation-selected Lahore ones (configs/best_hparams.json); the
# pretraining settings (<= 15 epochs x 250 steps of batch 1024 at lr x 2, patience 3; fine-tune at
# lr x 0.3, batch 256) were fixed
# before any run and are not tuned on test.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
hp() { $PY -c "import json;c=json.load(open('configs/best_hparams.json'))['$1'];print(f\"--lr {c['lr']} --dropout {c['dropout']} --wd {c['wd']}\")"; }
run() {  # tag, model, extra args...
  local tag=$1 m=$2; shift 2
  for s in 0 1 2; do
    [ -f results/runs/${tag}__s${s}.json ] && continue
    $PY -m src.train --model $m --seed $s --tag $tag $(hp $m) "$@" 2>&1 \
      | grep --line-buffered -E "TEST h=24|regional sites|Traceback|Error" | sed -u "s/^/[$tag s$s] /"
  done
}
run reg_ft       smogcast --pretrain-sites -1
run reg_joint    smogcast --pretrain-sites -1 --pretrain-mode joint
run reg_ft_gru   gru      --pretrain-sites -1
run reg_ft_n4    smogcast --pretrain-sites 4
run reg_ft_n8    smogcast --pretrain-sites 8
run reg_ft_n16   smogcast --pretrain-sites 16
run reg_ft_d128  smogcast --pretrain-sites -1 --d 128
echo "STAGE4 DONE"
