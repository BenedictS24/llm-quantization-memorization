#!/bin/bash

DEFAULT_MODEL_NAME="pythia-12b-duped-step143000"
MODEL_NAME="${1:-$DEFAULT_MODEL_NAME}"
SCRIPT_PATH="$(dirname "$0")/quantize_pythia12b.py"




for QUANT_MODE in nf4bit fp4bit 8bit; do
  echo "Running quantization for mode: $QUANT_MODE"
  python3 "$SCRIPT_PATH" --quant_mode "$QUANT_MODE" --model_name "$MODEL_NAME"
  if [ $? -ne 0 ]; then
    echo "Quantization failed for mode: $QUANT_MODE"
    exit 1
  fi
done

echo "All quantization modes completed."
