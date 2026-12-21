#!/bin/bash
# Final frozen-recipe models with SAVED weights, for external tests (embed2scale etc.).
# Training set = the loro_nych split's training part (everything except NY + Chesapeake), as for the untouched test.
# Tag suffix _final: the ORIGINAL nych outputs from 2026-11-17/19 are never overwritten; the nych scores these runs print are not used.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
L=logs/ship_clip; mkdir -p models/ship_final
while pgrep -f "train_umbra_ladder.py umbra_20m_enl4_floor" >/dev/null; do sleep 60; done
for s in 0 1 2 3 4; do
  [ -f models/ship_final/cutout_ship_s$s.pt ] || venv/bin/python -u scripts/train_cutout_cnn.py --split nych --keep ship --seed $s \
     --tag-suffix _final --save models/ship_final/cutout_ship_s$s.pt > $L/run_final_cutout_s$s.log 2>&1
done
for s in 0 1 2; do
  [ -f models/ship_final/vit_label_s$s.pt ] || venv/bin/python -u scripts/train_ship_clip.py --mode label --split nych --seed $s \
     --tag-suffix _final --save models/ship_final/vit_label_s$s.pt > $L/run_final_vit_s$s.log 2>&1
done
touch models/ship_final/DONE
