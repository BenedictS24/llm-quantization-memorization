#!/bin/bash

SCRIPT_PATH="$(dirname "$0")/k32_memorization_eval.py"

python3 "$SCRIPT_PATH" \
    --model_list \
        "pythia-12b-deduped-step143000" \
        "pythia-12b-deduped-step143000-8bit" \
        "pythia-12b-deduped-step143000-fp4bit" \
        "pythia-12b-deduped-step143000-nf4bit" \
    --dataset_split "deduped.12b" \
    --device "cuda:0" \
    --k 32 \
    --eval_token_count 32 \
    --number_of_tests 6000 \
    --save_results \
    --test_sequence_length 64 \
    --random_seed 42
