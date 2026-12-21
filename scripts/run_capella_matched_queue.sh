#!/bin/bash
# matched-intensity Umbra->Capella test, after the masked raw-scale run
cd "$(dirname "$0")/.."
until grep -q "capella vessels\|Traceback" logs/umbra_to_capella_masks.log 2>/dev/null; do sleep 60; done
CAPELLA_DIR='/Volumes/Machine Learning/chip_cache/capella_ladder_matched/' TAG=_matched nice -n 5 venv/bin/python -u scripts/umbra_to_capella.py > logs/umbra_to_capella_matched.log 2>&1
