#!/bin/bash


SCRIPT_PATH="$(dirname "$0")/merged_visualize_memorization_experiment.py"

python3 "$SCRIPT_PATH" \
    --file_end "mem_eval_pythia-12b-duped-step143000_plus_3_others_k4-48_end_of_sequence_21122025_1425.jsonl" \
    --file_start "mem_eval_pythia-12b-duped-step143000_plus_3_others_k4-48_start_of_sequence_22122025_1740.jsonl"
