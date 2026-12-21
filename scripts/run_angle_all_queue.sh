#!/bin/bash
# Queued 2026-11-11: runs after run_angle_queue.sh. 14 training-angle sets x 3 seeds, same 230 chips/class.
cd "$(dirname "$0")/.."
while pgrep -f run_angle_queue.sh >/dev/null; do sleep 120; done
mkdir -p logs/angle_all
for S in 0 1 2; do
  for A in "15" "30" "45" "60" "15 30" "15 45" "15 60" "30 45" "30 60" "45 60" "15 30 45" "15 30 60" "15 45 60" "30 45 60"; do
    venv/bin/python scripts/train_angle_all.py --train-angles $A --per-class 230 --seed $S > "logs/angle_all/run_${A// /+}_s$S.log" 2>&1
  done
done
echo "done $(date)" > logs/angle_all/QUEUE_DONE
