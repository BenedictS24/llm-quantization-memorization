#!/bin/bash

# Bash script to run run_eval.py with the current configuration
# Usage: ./run_eval.sh

SCRIPT_PATH="$(dirname "$0")/run_eval.py"

python3 "$SCRIPT_PATH" \
  --model_list \
    "pythia-12b-duped-step143000" \
    "pythia-12b-duped-step143000-8bit" \
    "pythia-12b-duped-step143000-fp4bit" \
    "pythia-12b-duped-step143000-nf4bit" \
  --tasks \
    arc_challenge \
    hellaswag \
    mmlu \
    truthfulqa_mc2 \
    winogrande \
    gsm8k \
  --shots 25 10 5 0 5 5 \
  --device cuda:0
