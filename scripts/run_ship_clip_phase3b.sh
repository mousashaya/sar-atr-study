#!/bin/bash
# Trimmed phase 3 (2026-11-16, user: don't spend 4 days on a pipeline we plan to replace).
# Waits for the running tgt32 gulfeast job, then: ship-only (tgt32) on remaining held-out regions s0,
# then image classifier (label) on all 5 held-out regions s1. Skips runs whose JSON exists. ~1 day.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
PY=venv/bin/python; L=logs/ship_clip; REG="gulfeast newengland gulf la puget"
while pgrep -f "train_ship_clip.py --mode label --mask tgt --mask-size 32 --split gulfeast" >/dev/null; do sleep 60; done
run() {
  local tag=$1 log=$2; shift 2
  if [ -f $L/${tag}_ViT-B-16_s${SEED}.json ]; then echo "skip $tag s$SEED"; return; fi
  echo "=== $tag s$SEED $(date)"
  $PY -u scripts/train_ship_clip.py "$@" --seed $SEED > $L/$log 2>&1
}
SEED=0
for R in $REG; do run label_tgt32_$R run_label_tgt32_loro_${R}_s0.log --mode label --mask tgt --mask-size 32 --split $R; done
SEED=1
for R in $REG; do run label_$R run_label_loro_${R}_s1.log --mode label --split $R; done
echo "=== PHASE3B DONE $(date)"; touch $L/PHASE3B_DONE
