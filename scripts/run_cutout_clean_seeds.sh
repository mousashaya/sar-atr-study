#!/bin/bash
# After static-harbor removal: cutout CNN, gate-passing ships, 5 held-out regions x seeds 0-4.
cd "$(dirname "$0")/.."
while pgrep -f build_cutout_clean.py >/dev/null; do sleep 30; done
for s in 0 1 2 3 4; do for r in gulfeast newengland gulf la puget; do
  [ -f logs/ship_clip/cutout_clean_ship_${r}_s${s}_probs.npz ] && continue
  echo "=== cutout clean ship ${r} s${s} $(date)"
  venv/bin/python -u scripts/train_cutout_cnn.py --split $r --keep ship --seed $s --cache clean
done; done
touch logs/ship_clip/CUTOUT_CLEAN_DONE
