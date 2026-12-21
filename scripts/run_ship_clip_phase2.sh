#!/bin/bash
# Ship paper phase 2 (2026-11-14): leave-one-region-out, image classifier vs CLIP (full captions), seed 0.
# Waits for the masking runs (phase 1b). ~2-3.5 h per run, 10 runs.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
while [ ! -f logs/ship_clip/PHASE1B_DONE ]; do sleep 120; done
for R in gulfeast newengland gulf la puget; do
  for M in label clip; do
    echo "=== $R $M $(date)"
    venv/bin/python -u scripts/train_ship_clip.py --mode $M --caption full --split $R --seed 0 \
        > logs/ship_clip/run_${M}_loro_${R}_s0.log 2>&1
  done
done
echo "=== PHASE2 DONE $(date)"; touch logs/ship_clip/PHASE2_DONE
