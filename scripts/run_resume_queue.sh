#!/bin/bash
# Resume after killing the thrashing NY run (2026-11-10). One GPU job at a time.
cd "$(dirname "$0")/.."
for H in ny gulf; do
  venv/bin/python scripts/train_loro.py --holdout $H --view crop96 --balance none > logs/loro/run_crop96_none_${H}.log 2>&1
done
echo "loro done $(date)" > logs/loro/QUEUE_DONE
mkdir -p logs/angle_heldout
for S in 0 1 2; do
  for A in "15" "30" "60" "15 30" "30 60" "15 30 60"; do
    venv/bin/python scripts/train_angle_heldout.py --test-angle 45 --train-angles $A --per-class 230 --seed $S > "logs/angle_heldout/run_t45_${A// /+}_s$S.log" 2>&1
  done
done
for A in "15" "45" "60" "15 45 60"; do
  venv/bin/python scripts/train_angle_heldout.py --test-angle 30 --train-angles $A --per-class 230 --seed 0 > "logs/angle_heldout/run_t30_${A// /+}_s0.log" 2>&1
done
echo "done $(date)" > logs/angle_heldout/QUEUE_DONE
