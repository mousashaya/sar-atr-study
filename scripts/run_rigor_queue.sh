#!/bin/bash
# Rigor queue (2026-11-17, user: "use the gpu it is yours"). One GPU job at a time; skips finished runs.
#  1. untouched holdout (NY + Chesapeake, never used for any design choice): cutout CNN 5 seeds
#  2. architecture control: SAME small CNN on the 960 m crop the ViT sees, 5 LORO regions + nych, 5 seeds
#  3. untouched holdout: full-crop ViT (label) seeds 0-2
#  4. full-crop ViT seeds 1-2 on the 5 LORO regions (baseline gets several seeds too)
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
PY=venv/bin/python; L=logs/ship_clip; REG="gulfeast newengland gulf la puget"
cnn() {  # tag split seed extra...
  local tag=$1 sp=$2 sd=$3; shift 3
  [ -f $L/${tag}.json ] && { echo "skip $tag"; return; }
  echo "=== $tag $(date)"; $PY -u scripts/train_cutout_cnn.py --split $sp --seed $sd "$@" > $L/run_${tag}.log 2>&1
}
vit() {  # split seed
  local tag=label_$1_ViT-B-16_s$2
  [ -f $L/${tag}.json ] && { echo "skip $tag"; return; }
  echo "=== $tag $(date)"; $PY -u scripts/train_ship_clip.py --mode label --split $1 --seed $2 > $L/run_label_loro_$1_s$2.log 2>&1
}
for s in 0 1 2 3 4; do cnn cutout_ship_nych_s$s nych $s --keep ship; done
while pgrep -f build_crop96_small.py >/dev/null; do sleep 30; done
for s in 0 1 2 3 4; do for R in $REG nych; do cnn smallcnn_crop96_${R}_s$s $R $s --cache crop96; done; done
for s in 0 1 2; do vit nych $s; done
for s in 1 2; do for R in $REG; do vit $R $s; done; done
echo "=== RIGOR QUEUE DONE $(date)"; touch $L/RIGOR_DONE
