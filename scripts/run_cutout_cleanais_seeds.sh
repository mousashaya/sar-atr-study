#!/bin/bash
# AIS empty-berth cleaning: cutout CNN, gate-passing ships, 5 DEVELOPMENT regions x seeds 0-4 (never nych).
# Waits for the cache rebuild and for the re-ID probe (one GPU job at a time).
cd "$(dirname "$0")/.."
while [ ! -f data/clip_ships/cutout_cleanais_meta.csv ] || [ ! -f logs/reid/DONE ]; do sleep 120; done
for s in 0 1 2 3 4; do for r in gulfeast newengland gulf la puget; do
  [ -f logs/ship_clip/cutout_cleanais_ship_${r}_s${s}_probs.npz ] && continue
  echo "=== cutout cleanais ship ${r} s${s} $(date)"
  venv/bin/python -u scripts/train_cutout_cnn.py --split $r --keep ship --seed $s --cache cleanais
done; done
touch logs/ship_clip/CUTOUT_CLEANAIS_DONE
