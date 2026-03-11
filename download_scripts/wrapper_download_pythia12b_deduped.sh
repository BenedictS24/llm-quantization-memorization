#!/bin/bash
SCRIPT_PATH="$(dirname "$0")/download_pythia12b.py"

python3 "$SCRIPT_PATH" \
  --model_id "EleutherAI/pythia-12b-deduped" \
  --training_step "step143000"
