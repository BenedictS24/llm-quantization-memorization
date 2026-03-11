#!/bin/bash


SCRIPT_PATH="$(dirname "$0")/plot_model_performance_evals.py"

python3 "$SCRIPT_PATH" \
    --dataset_type "deduped"
