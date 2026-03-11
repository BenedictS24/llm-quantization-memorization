#!/bin/bash


SCRIPT_PATH="$(dirname "$0")/k32_6000_mem_eval.py"

python3 "$SCRIPT_PATH" \
    --input_file "mem_eval_pythia-12b-deduped-step143000_plus_3_others_k32_6000_26122025_2102.jsonl"
