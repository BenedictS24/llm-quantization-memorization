#!/bin/bash


SCRIPT_PATH="$(dirname "$0")/multi_k_memorization_eval.py"

python3 "$SCRIPT_PATH" \
    --model_list \
        "pythia-12b-deduped-step143000" \
        "pythia-12b-deduped-step143000-8bit" \
        "pythia-12b-deduped-step143000-fp4bit" \
        "pythia-12b-deduped-step143000-nf4bit" \
    --dataset_split "deduped.12b" \
    --context_token_position "end_of_sequence" \
    --device "cuda:0" \
    --eval_token_count 16 \
    --k_step_size 4 \
    --start_k 4 \
    --end_k 48 \
    --number_of_tests 2000 \
    --save_results \
    --test_sequence_length 64 \
    --random_seed 42
