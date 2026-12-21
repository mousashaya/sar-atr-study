#!/bin/bash
# Paper 2 masking controls with ConvNeXt-Small (2026-11-09). Seed 0 of every condition first, then seeds 1 and 2.
cd "$(dirname "$0")/.."
while [ ! -f "/Volumes/Machine Learning/atr_cache/atr_scene_test.npz" ] || pgrep -f build_atr_cache.py >/dev/null; do sleep 60; done
mkdir -p logs/mask_controls
for S in 0 1 2; do
  for J in "mstar full 0" "mstar bg 64" "mstar bg 96" "mstar tgt 64" \
           "atr_soc full 0" "atr_soc bg 80" "atr_soc tgt 80" "atr_soc maskpos 80" \
           "atr_scene full 0" "atr_scene bg 80" "atr_scene tgt 80" "atr_scene maskpos 80"; do
    set -- $J
    venv/bin/python scripts/train_mask.py --data $1 --cond $2 --size ${3/#0/80} --seed $S > logs/mask_controls/run_${1}_${2}${3}_s${S}.log 2>&1
  done
done
echo "done $(date)" > logs/mask_controls/QUEUE_DONE
