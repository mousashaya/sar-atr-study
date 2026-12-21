#!/bin/bash
# After scripts/match_ships.py: pause the rigor queue at a job boundary, train the cutout CNN on one-to-one MATCHED
# blobs (5 LORO regions + nych, 5 seeds; ~40 s each), then restart the rigor queue (it skips finished runs).
cd "$(dirname "$0")/.."
PY=venv/bin/python; L=logs/ship_clip
while pgrep -f match_ships.py >/dev/null; do sleep 60; done
[ -f data/clip_ships/cutout_matched_meta.csv ] || { echo "match failed"; exit 1; }
pkill -f run_rigor_queue.sh; echo "rigor queue paused $(date)"
while pgrep -f "train_cutout_cnn.py|train_ship_clip.py" >/dev/null; do sleep 20; done
for s in 0 1 2 3 4; do for R in gulfeast newengland gulf la puget nych; do
  T=cutout_matched_ship_${R}_s$s; [ -f $L/$T.json ] && continue
  echo "=== $T $(date)"; $PY -u scripts/train_cutout_cnn.py --split $R --seed $s --keep ship --cache matched > $L/run_$T.log 2>&1
done; done
echo "=== MATCHED DONE $(date)"; touch $L/MATCHED_DONE
nohup caffeinate -i nice -n 5 bash scripts/run_rigor_queue.sh >> logs/rigor_queue.log 2>&1 &
