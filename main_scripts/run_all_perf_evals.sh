#!/bin/bash


PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_ROOT"

LOG_FILE="$PROJECT_ROOT/logs/perf_eval_$(date +%d-%b-%Y_%H-%M-%S).log"
mkdir -p "$PROJECT_ROOT/logs"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "====================================="
echo "Performance Evaluation Run Started"
echo "Date: $(date)"
echo "Log file: $LOG_FILE"
echo "====================================="

python3 test_scripts/test_versions.py

rm -rf models/

python3 download_scripts/download_pythia12b.py \
  --model_id "EleutherAI/pythia-12b-deduped" \
  --training_step "step143000"


for QUANT_MODE in nf4bit fp4bit 8bit; do
  echo "Running quantization for mode: $QUANT_MODE"
  python3 quantization_scripts/quantize_pythia12b.py \
   --quant_mode "$QUANT_MODE" \
   --model_name "pythia-12b-deduped-step143000"
  if [ $? -ne 0 ]; then
    echo "Quantization failed for mode: $QUANT_MODE"
    exit 1
  fi
done

python3 test_performance/run_eval.py \
  --model_list \
    "pythia-12b-deduped-step143000" \
    "pythia-12b-deduped-step143000-8bit" \
    "pythia-12b-deduped-step143000-fp4bit" \
    "pythia-12b-deduped-step143000-nf4bit" \
  --tasks \
    arc_challenge \
    hellaswag \
    mmlu \
    truthfulqa_mc2 \
    winogrande \
    gsm8k \
  --shots 25 10 5 0 5 5 \


rm -rf models/

rm -rf models/
python3 download_scripts/download_pythia12b.py \
  --model_id "EleutherAI/pythia-12b" \
  --training_step "step143000"


for QUANT_MODE in nf4bit fp4bit 8bit; do
  echo "Running quantization for mode: $QUANT_MODE"
  python3 quantization_scripts/quantize_pythia12b.py \
   --quant_mode "$QUANT_MODE" \
   --model_name "pythia-12b-duped-step143000"
  if [ $? -ne 0 ]; then
    echo "Quantization failed for mode: $QUANT_MODE"
    exit 1
  fi
done

python3 test_performance/run_eval.py \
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

echo "====================================="
echo "Performance Evaluation Run Completed"
echo "Date: $(date)"
echo "====================================="
