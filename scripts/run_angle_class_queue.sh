#!/bin/bash
# Partial-library angle test (2026-11-11). Waits for the angle_all queue so only one GPU job runs at a time.
# Pairs span gaps of 15/30/45 deg; their all-classes-held-out baselines (seed 0) are 71.5 / 41.6 / 22.0.
cd "$(dirname "$0")/.."
PY=venv/bin/python
while [ ! -f logs/angle_all/QUEUE_DONE ]; do sleep 300; done
mkdir -p logs/angle_heldout_class
for P in "30 45" "15 45" "15 60"; do
  set -- $P
  for F in 0 1 2 3; do
    f="logs/angle_heldout_class/run_train$1_test$2_fold${F}_s0.log"
    grep -q "^TEST" "$f" 2>/dev/null && continue
    $PY scripts/train_angle_heldout_class.py --train-angle $1 --test-angle $2 --fold $F --seed 0 > "$f" 2>&1
  done
done
echo "done $(date)" > logs/angle_heldout_class/QUEUE_DONE
