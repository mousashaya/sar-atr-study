#!/bin/bash
# Resume after 2026-11-11 OOM reboot: last t45 run, t30 runs, then the full angle_all queue (one GPU job at a time).
cd "$(dirname "$0")/.."
PY=venv/bin/python
venv/bin/python scripts/train_angle_heldout.py --test-angle 45 --train-angles 15 30 60 --per-class 230 --seed 2 > "logs/angle_heldout/run_t45_15+30+60_s2.log" 2>&1
for A in "15" "45" "60" "15 45 60"; do
  $PY scripts/train_angle_heldout.py --test-angle 30 --train-angles $A --per-class 230 --seed 0 > "logs/angle_heldout/run_t30_${A// /+}_s0.log" 2>&1
done
echo "done $(date)" > logs/angle_heldout/QUEUE_DONE
mkdir -p logs/angle_all
for S in 0 1 2; do
  for A in "15" "30" "45" "60" "15 30" "15 45" "15 60" "30 45" "30 60" "45 60" "15 30 45" "15 30 60" "15 45 60" "30 45 60"; do
    f="logs/angle_all/run_${A// /+}_s$S.log"
    grep -q "^TEST" "$f" 2>/dev/null && continue
    $PY scripts/train_angle_all.py --train-angles $A --per-class 230 --seed $S > "$f" 2>&1
  done
done
echo "done $(date)" > logs/angle_all/QUEUE_DONE
