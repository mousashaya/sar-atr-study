#!/bin/bash
# SARATR-X (HiViT-Base, SAR-pretrained) background controls for paper 2 (2026-11-12), answering the GRSL reviewers'
# "no comparison with SARATR-X". Same protocol as the ConvNeXt runs (train_mask.py), batch 64.
# Waits for the partial-library seed queue so only one GPU job runs at a time. Seed 0 for all conditions first.
cd "$(dirname "$0")/.."
PY=venv/bin/python
while [ ! -f logs/angle_heldout_class/QUEUE_DONE_s12 ]; do sleep 300; done
mkdir -p logs/mask_controls_saratrx
CONDS="mstar:full:0 mstar:bg:96 atr_soc:full:0 atr_soc:bg:80 atr_scene:full:0 atr_scene:tgt:80 atr_scene:bg:80"
for S in 0 1 2; do
  for C in $CONDS; do
    IFS=: read D K Z <<< "$C"
    f="logs/mask_controls_saratrx/run_${D}_${K}${Z}_s$S.log"
    grep -q "^TEST" "$f" 2>/dev/null && continue
    $PY scripts/train_mask.py --arch saratrx --bs 64 --data $D --cond $K --size $Z --seed $S > "$f" 2>&1
  done
done
echo "done $(date)" > logs/mask_controls_saratrx/QUEUE_DONE
