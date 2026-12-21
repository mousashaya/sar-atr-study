#!/bin/bash
# after the main Umbra->Capella run finishes (its log ends with "capella vessels"), test the masked 2 m views
cd "$(dirname "$0")/.."
until grep -q "capella vessels\|Traceback" logs/umbra_to_capella.log; do sleep 60; done
nice -n 5 venv/bin/python -u scripts/umbra_to_capella.py 2m_shiponly 2m_bgonly > logs/umbra_to_capella_masks.log 2>&1
