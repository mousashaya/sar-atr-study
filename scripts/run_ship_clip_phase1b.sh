#!/bin/bash
# Ship masking controls (2026-11-14): image classifier with background only / ship only, random-vessel split, seed 0.
# Waits for phase 1. Mask = 32 x 32 original px (320 m) square centred on the located ship.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
while [ ! -f logs/ship_clip/PHASE1_DONE ]; do sleep 120; done
for M in bg tgt; do
  echo "=== label mask $M $(date)"
  venv/bin/python -u scripts/train_ship_clip.py --mode label --mask $M --mask-size 32 --split vessel --seed 0 \
      > logs/ship_clip/run_label_${M}32_vessel_s0.log 2>&1
done
echo "=== PHASE1B DONE $(date)"; touch logs/ship_clip/PHASE1B_DONE
