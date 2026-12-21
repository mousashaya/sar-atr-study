#!/bin/bash
# waits for the Umbra mask controls, then runs the S1 re-ID probe (one GPU job at a time)
cd "$(dirname "$0")/.."
while [ ! -f logs/umbra_ladder/DONE_umbra_2m_shiponly_umbra_2m_bgonly ]; do sleep 120; done
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 venv/bin/python scripts/reid_probe.py > logs/reid_probe.log 2>&1
