#!/bin/bash
cd "$(dirname "$0")/.."
while [ ! -f models/ship_final/DONE ]; do sleep 300; done
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 venv/bin/python scripts/eval_ext_embed2scale.py > logs/ext_embed2scale_eval.log 2>&1
