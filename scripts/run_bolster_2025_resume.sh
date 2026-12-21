#!/bin/bash
# Resume of run_bolster_2025.sh after the 2026-11-11 OOM reboot: Oregon from 2025-12, then remaining regions. AIS 2025 already complete.
cd "$(dirname "$0")/.."
PY=venv/bin/python
ENDS="01-31 02-28 03-31 04-30 05-31 06-30 07-31 08-31 09-30 10-31 11-30 12-31"
run_month() { # R r E
  local R=$1 r=$2 E=$3 M=${3%-*}
  echo "=== $R 2025-$M download $(date)"
  $PY -u scripts/download_new_regions.py --region $R --start 2025-$M-01 --end 2025-$E --out-dir sentinel1_${r}_2025 \
      >> logs/bolster2025_download_$R.log 2>&1 || { echo "download failed $R $M"; return; }
  $PY -u scripts/chip_ships_regions.py --region $R --min-length 25 --backbone-patches 0 --delete-scenes \
      --scene-dir sentinel1_${r}_2025 --out-dir sar_ship_chips_${r}_2025 >> logs/bolster2025_chip_$R.log 2>&1
}
done_region() { echo "=== $1 2025 done $(date): $(find "/Volumes/Machine Learning/sar_ship_chips_${2}_2025" -name '*.npz' | wc -l) chips"; }
echo "=== RESUME after reboot $(date)"
run_month Oregon oregon 12-31; done_region Oregon oregon
for R in Hawaii Puget Chesapeake LA NY GulfOpen; do
  r=$(echo $R | tr A-Z a-z)
  for E in $ENDS; do run_month $R $r $E; done
  done_region $R $r
done
echo "=== 2025 ALL DONE $(date)"
