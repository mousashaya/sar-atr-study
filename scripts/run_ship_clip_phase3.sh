#!/bin/bash
# Ship paper phase 3 (2026-11-16): waits for phase 2, then (in priority order)
#  A. ship-only (tgt32) image classifier on the 5 held-out regions, seed 0  <- does focusing on the ship travel better?
#  B. seed 1: held-out regions (label + CLIP full), then random-split key conditions
#  C. seed 2: same
#  D. background-only (bg32) on held-out regions, seed 0 (optional, last)
# ~2.3 h per run, 40 runs ~ 4 days. Skips any run whose result JSON already exists (safe to restart).
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
PY=venv/bin/python; L=logs/ship_clip; REG="gulfeast newengland gulf la puget"
while [ ! -f $L/PHASE2_DONE ]; do sleep 120; done
run() {  # run <tag> <log> <args...>
  local tag=$1 log=$2; shift 2
  if [ -f $L/${tag}_ViT-B-16_s${SEED}.json ]; then echo "skip $tag s$SEED"; return; fi
  echo "=== $tag s$SEED $(date)"
  $PY -u scripts/train_ship_clip.py "$@" --seed $SEED > $L/$log 2>&1
}
SEED=0
for R in $REG; do run label_tgt32_$R run_label_tgt32_loro_${R}_s0.log --mode label --mask tgt --mask-size 32 --split $R; done
for SEED in 1 2; do
  for R in $REG; do
    run label_$R     run_label_loro_${R}_s$SEED.log --mode label --split $R
    run clip_full_$R run_clip_loro_${R}_s$SEED.log  --mode clip --caption full --split $R
  done
  run label_vessel           run_mode_label_vessel_s$SEED.log              --mode label --split vessel
  run clip_full_vessel       run_mode_clip_caption_full_vessel_s$SEED.log  --mode clip --caption full --split vessel
  run clip_type_vessel       run_mode_clip_caption_type_vessel_s$SEED.log  --mode clip --caption type --split vessel
  run label_bg32_vessel      run_label_bg32_vessel_s$SEED.log              --mode label --mask bg --mask-size 32 --split vessel
  run label_tgt32_vessel     run_label_tgt32_vessel_s$SEED.log             --mode label --mask tgt --mask-size 32 --split vessel
done
SEED=0
for R in $REG; do run label_bg32_$R run_label_bg32_loro_${R}_s0.log --mode label --mask bg --mask-size 32 --split $R; done
echo "=== PHASE3 DONE $(date)"; touch $L/PHASE3_DONE
