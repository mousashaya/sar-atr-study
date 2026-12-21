#!/bin/bash
# after the cleanais CNN seeds (one GPU job at a time): speckle-matched Umbra ladder views
cd "$(dirname "$0")/.."
while [ ! -f logs/ship_clip/CUTOUT_CLEANAIS_DONE ]; do sleep 120; done
venv/bin/python scripts/train_umbra_ladder.py umbra_10m_enl4 umbra_20m_enl4 umbra_20m_enl4_floor > logs/umbra_speckle.log 2>&1
