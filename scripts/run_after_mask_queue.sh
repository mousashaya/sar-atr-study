#!/bin/bash
# Runs AFTER run_mask_queue.sh so only one GPU job is alive at a time (two at once got LORO folds OOM-killed, 2026-11-09).
cd "$(dirname "$0")/.."
while pgrep -f run_mask_queue.sh >/dev/null; do sleep 120; done
# 1) LORO folds that were killed + unbalanced comparison
for V in crop96 full; do
  venv/bin/python scripts/train_loro.py --holdout chesapeake --view $V --balance rl > logs/loro/run_${V}_rl_chesapeake.log 2>&1
done
for H in la ny gulf; do
  venv/bin/python scripts/train_loro.py --holdout $H --view crop96 --balance none > logs/loro/run_crop96_none_${H}.log 2>&1
done
echo "loro done $(date)" > logs/loro/QUEUE_DONE
# 2) corrected angle ablation (fixed held-out test angle, equal chips per class)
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
