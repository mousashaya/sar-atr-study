#!/bin/bash
# Overnight leave-one-region-out queue (2026-11-08). Waits for the chip cache, then runs folds in order of usefulness.
cd "$(dirname "$0")/.."
while [ ! -f "/Volumes/Machine Learning/chip_cache/meta.csv" ]; do sleep 60; done
# baselines already in logs/loro/baselines.txt
for H in la ny gulf puget chesapeake; do
  for V in crop96 full; do
    venv/bin/python scripts/train_loro.py --holdout $H --view $V --balance rl > logs/loro/run_${V}_rl_${H}.log 2>&1
  done
done
for H in la ny gulf; do
  venv/bin/python scripts/train_loro.py --holdout $H --view crop96 --balance none > logs/loro/run_crop96_none_${H}.log 2>&1
done
echo "queue done $(date)" > logs/loro/QUEUE_DONE
