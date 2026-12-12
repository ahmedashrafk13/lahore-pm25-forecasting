#!/usr/bin/env bash
# Stage 4 post-processing: pooled LightGBM blend, leaderboards, failure analysis, figures.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY -m src.blend --a reg_ft --b lgbm
$PY -m src.blend --a reg_ft --b lgbm_pooled
for s in test test2 val; do $PY -m src.evaluate --split $s > results/evaluate_$s.log; done
$PY -m src.error_analysis --models persistence,lgbm,lgbm_pooled,smogcast,reg_ft_zeroshot,reg_ft --suffix _regional; $PY -m src.error_analysis --split test2 --models persistence,lgbm,lgbm_pooled,smogcast,reg_ft_zeroshot,reg_ft --suffix _regional
$PY -m src.regional_report
$PY -m src.cross_city eval_regional > results/cross_city_regional.log 2>&1
