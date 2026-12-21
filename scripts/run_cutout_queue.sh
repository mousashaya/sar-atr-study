#!/bin/bash
# Cutout CNN on the 5 held-out regions (seed 0): all found blobs, then gate-passing blobs only.
cd "$(dirname "$0")/.."
while pgrep -f build_cutout_cache.py >/dev/null; do sleep 30; done
for keep in found ship; do
  for r in gulfeast newengland gulf la puget; do
    [ -f logs/ship_clip/cutout_${keep}_${r}_s0.json ] && continue
    echo "=== cutout ${keep} ${r} $(date)"
    venv/bin/python -u scripts/train_cutout_cnn.py --split $r --keep $keep --seed 0
  done
done
touch logs/ship_clip/CUTOUT_DONE
