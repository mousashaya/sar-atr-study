#!/bin/bash
# Ship SAR-CLIP phase 1 (2026-11-14): random-vessel split, seed 0, all six conditions. ~3 h per trained run on MPS.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1          # stale HF token on this Mac breaks the weight download check
PY=venv/bin/python
run() { echo "=== $* $(date)"; $PY -u scripts/train_ship_clip.py "$@" --split vessel --seed 0 > "logs/ship_clip/run_$(echo "$@" | tr ' ' '_' | tr -d '-')_vessel_s0.log" 2>&1; }
mkdir -p logs/ship_clip
run --mode frozen
run --mode label
run --mode clip --caption full
run --mode shuffled --caption full
run --mode clip --caption type
run --mode clip --caption len
echo "=== PHASE1 DONE $(date)"; touch logs/ship_clip/PHASE1_DONE
