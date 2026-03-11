#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

INPUT_FILE="mem_eval_pythia-12b-deduped-step143000_plus_3_others_k4-48_end_of_sequence_25122025_1445.jsonl"

python3 "${SCRIPT_DIR}/visualize_memorization_experiment.py" \
    --input_file "${INPUT_FILE}"

echo "Plot generation complete!"
