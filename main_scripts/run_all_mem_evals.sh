#!/bin/bash
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_ROOT"

python3 test_scripts/test_versions.py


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


python3 test_memorization/multi_k_memorization_eval.py \
    --model_list \
        "pythia-12b-duped-step143000" \
        "pythia-12b-duped-step143000-8bit" \
        "pythia-12b-duped-step143000-fp4bit" \
        "pythia-12b-duped-step143000-nf4bit" \
    --dataset_split "duped.12b" \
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

python3 test_memorization/multi_k_memorization_eval.py \
    --model_list \
        "pythia-12b-duped-step143000" \
        "pythia-12b-duped-step143000-8bit" \
        "pythia-12b-duped-step143000-fp4bit" \
        "pythia-12b-duped-step143000-nf4bit" \
    --dataset_split "duped.12b" \
    --context_token_position "start_of_sequence" \
    --device "cuda:0" \
    --eval_token_count 16 \
    --k_step_size 4 \
    --start_k 4 \
    --end_k 48 \
    --number_of_tests 2000 \
    --save_results \
    --test_sequence_length 64 \
    --random_seed 42

python3 test_memorization/k32_memorization_eval.py \
    --model_list \
        "pythia-12b-duped-step143000" \
        "pythia-12b-duped-step143000-8bit" \
        "pythia-12b-duped-step143000-fp4bit" \
        "pythia-12b-duped-step143000-nf4bit" \
    --dataset_split "duped.12b" \
    --device "cuda:0" \
    --k 32 \
    --eval_token_count 32 \
    --number_of_tests 6000 \
    --save_results \
    --test_sequence_length 64 \
    --random_seed 42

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

python3 test_memorization/multi_k_memorization_eval.py \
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

python3 test_memorization/k32_memorization_eval.py \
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


rm -rf models/