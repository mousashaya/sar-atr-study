#!/bin/bash
# waits for the ladder run, then trains the ship-only / background-only controls (one GPU job at a time)
cd "$(dirname "$0")/.."
while [ ! -f logs/umbra_ladder/DONE ]; do sleep 120; done
venv/bin/python scripts/train_umbra_ladder.py umbra_2m_shiponly umbra_2m_bgonly > logs/umbra_mask.log 2>&1
