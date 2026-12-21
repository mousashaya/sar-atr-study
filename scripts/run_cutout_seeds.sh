#!/bin/bash
# Cutout CNN (gate-passing ships), 5 held-out regions x seeds 0-4, saving per-chip probabilities (ensemble + subsets).
cd "$(dirname "$0")/.."
for s in 0 1 2 3 4; do for r in gulfeast newengland gulf la puget; do
  [ -f logs/ship_clip/cutout_ship_${r}_s${s}_probs.npz ] && continue
  echo "=== cutout ship ${r} s${s} $(date)"
  venv/bin/python -u scripts/train_cutout_cnn.py --split $r --keep ship --seed $s
done; done
touch logs/ship_clip/CUTOUT_SEEDS_DONE
