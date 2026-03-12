#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_ROOT"

python3 plots/plotting_scripts/visualize_memorization_experiment.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results/duped" \
    --input_file mem_eval_pythia-12b-duped-step143000_plus_3_others_k4-48_end_of_sequence_30122025_1512.jsonl

python3 plots/plotting_scripts/k32_6000_mem_eval.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results/duped" \
    --input_file mem_eval_pythia-12b-duped-step143000_plus_3_others_k32_6000_01012026_1048.jsonl


python3 tables/memory_comparison.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results" \
    --output_dir "$PROJECT_ROOT/tables/tables"

python3 tables/runtime_comparison.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results" \
    --output_dir "$PROJECT_ROOT/tables/tables"

python3 plots/plotting_scripts/merged_visualize_memorization_experiment.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results/duped" \
    --file_end mem_eval_pythia-12b-duped-step143000_plus_3_others_k4-48_end_of_sequence_30122025_1512.jsonl \
    --file_start mem_eval_pythia-12b-duped-step143000_plus_3_others_k4-48_start_of_sequence_31122025_1314.jsonl

python3 plots/plotting_scripts/plot_model_performance_evals.py \
    --dataset_type duped \
    --input_dir "$PROJECT_ROOT/data/perf_eval_results/Open_LLM_Leaderboard_v1/duped" \
    --output_dir "$PROJECT_ROOT/plots/perf_eval/Open_LLM_Leaderboard_v1/duped"

python3 plots/plotting_scripts/plot_model_performance_evals.py \
    --dataset_type duped \
    --input_dir "$PROJECT_ROOT/data/perf_eval_results/Pythia_Hugging_Face_eval/duped" \
    --output_dir "$PROJECT_ROOT/plots/perf_eval/Pythia_Hugging_Face_eval/duped"


python3 plots/plotting_scripts/visualize_memorization_experiment.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results/deduped" \
    --input_file mem_eval_pythia-12b-deduped-step143000_plus_3_others_k4-48_end_of_sequence_02012026_1605.jsonl

python3 plots/plotting_scripts/k32_6000_mem_eval.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results/deduped" \
    --input_file mem_eval_pythia-12b-deduped-step143000_plus_3_others_k32_6000_03012026_1413.jsonl


python3 plots/plotting_scripts/plot_model_performance_evals.py \
    --dataset_type deduped \
    --input_dir "$PROJECT_ROOT/data/perf_eval_results/Open_LLM_Leaderboard_v1/deduped" \
    --output_dir "$PROJECT_ROOT/plots/perf_eval/Open_LLM_Leaderboard_v1/deduped"

python3 plots/plotting_scripts/plot_model_performance_evals.py \
    --dataset_type deduped \
    --input_dir "$PROJECT_ROOT/data/perf_eval_results/Pythia_Hugging_Face_eval/deduped" \
    --output_dir "$PROJECT_ROOT/plots/perf_eval/Pythia_Hugging_Face_eval/deduped"

python3 tables/memory_paper_eval_comparison.py \
    --input_dir "$PROJECT_ROOT/data/mem_eval_results" \
    --output_dir "$PROJECT_ROOT/tables/tables"

python3 tables/performance_comparison.py \
    --input_dir "$PROJECT_ROOT/data/perf_eval_results" \
    --output_dir "$PROJECT_ROOT/tables/tables"
