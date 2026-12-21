#!/bin/bash
# Memory watchdog (2026-11-11, after OOM reboot). Only touches defense processes.
# LEVEL 1 (free<20% or swap>6GB): SIGSTOP the 2025 download/chip pipeline.
# LEVEL 2 (free<10% or swap>16GB): also SIGSTOP angle training.
# Resume everything when free>35% and swap<4GB. Heartbeat every 10 min.
LOG=logs/mem_watchdog.log
PIPE='run_bolster_2025_resume|download_new_regions|chip_ships_regions|unzip.*sentinel1_'
TRAIN='train_angle_heldout|train_angle_all|run_angle_resume|train_mask|train_ship_clip'
state=0; n=0
say() { echo "$(date '+%F %T') $*" >> $LOG; }
sig() { for p in $(pgrep -f "$2"); do kill -$1 $p 2>/dev/null; done; }
say "START watchdog pid $$"
while true; do
  free=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/percentage/{gsub("%","",$2);print $2}')
  swap=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2); gsub("M","",v); print int(v)}}')
  [ -z "$free" ] && { sleep 15; continue; }
  top3=$(ps -axm -o rss=,pid=,command= | awk 'NR<4{c=$3; sub(/.*\//,"",c); a=($4 ~ /\.py$/)?$4:""; sub(/.*\//,"",a); printf "%.1fG:%s%s ", $1/1048576, c, (a?"("a")":"")}')
  if [ "$free" -lt 10 ] || [ "$swap" -gt 16000 ]; then
    if [ $state -lt 2 ]; then sig STOP "$PIPE"; sig STOP "$TRAIN"; state=2; say "CRIT free=${free}% swap=${swap}M -> PAUSED pipeline+training | $top3"; fi
  elif [ "$free" -lt 20 ] || [ "$swap" -gt 6000 ]; then
    if [ $state -lt 1 ]; then sig STOP "$PIPE"; state=1; say "WARN free=${free}% swap=${swap}M -> PAUSED pipeline | $top3"; fi
  elif [ "$free" -gt 35 ] && [ "$swap" -lt 4000 ] && [ $state -gt 0 ]; then
    sig CONT "$TRAIN"; sig CONT "$PIPE"; state=0; say "RESUME free=${free}% swap=${swap}M -> all continued"
  fi
  n=$((n+1)); [ $((n % 40)) -eq 1 ] && say "ok free=${free}% swap=${swap}M state=$state | $top3"
  sleep 15
done
