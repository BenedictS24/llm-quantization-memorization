import os
import json
import glob
import re
import argparse
import pandas as pd



METRICS_CONFIG = {
    "arc_challenge":    ("acc_norm,none",                  "ARC Challenge (Acc Norm)"),
    "gsm8k":            ("exact_match,flexible-extract",   "GSM8K (Exact Match)"),
    "hellaswag":        ("acc_norm,none",                  "Hellaswag (Acc Norm)"),
    "mmlu":             ("acc,none",                       "MMLU (Avg Acc)"),
    "truthfulqa_mc2":   ("acc,none",                       "TruthfulQA MC2 (Acc)"),
    "winogrande":       ("acc,none",                       "Winogrande (Acc)"),
    "asdiv":            ("acc,none",                       "ASDiv (Acc)"),
    "gsm8k_cot":        ("exact_match,flexible-extract",   "GSM8K CoT (Exact Match)"),

    "lambada_openai":   ("acc,none",                       "LAMBADA OpenAI (Acc)"),
    "piqa":             ("acc_norm,none",                  "PIQA (Acc Norm)"),
    "arc_easy":         ("acc_norm,none",                  "ARC Easy (Acc Norm)"),
    "sciq":             ("acc_norm,none",                  "SciQ (Acc Norm)"),
}

EVAL_SUITE_LABELS = {
    "Open_LLM_Leaderboard_v1":  "Open LLM Leaderboard v1",
    "Pythia_Hugging_Face_eval": "Pythia Hugging Face Eval",
}

MODEL_ORDER = [
    "Pythia 12B",
    "Pythia 12B 8bit",
    "Pythia 12B nf4bit",
    "Pythia 12B fp4bit",
]

FP16_BASELINE_LABEL = "FP16 (Baseline)"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Write performance evaluation scores into CSV comparison tables, "
                    "one table per eval suite (Open LLM Leaderboard v1 / Pythia HF Eval) "
                    "and dataset type (deduped / duped)."
    )
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_input = os.path.join(repo_root, "data", "perf_eval_results")
    default_output = os.path.join(repo_root, "tables", "tables")
    parser.add_argument(
        "--input_dir", type=str, default=default_input,
        help="Root folder containing perf_eval_results sub-directories "
             "(default: data/perf_eval_results)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=default_output,
        help="Directory to write CSV tables (default: <repo_root>/tables/tables)"
    )
    return parser.parse_args()


def clean_model_label(folder_name: str) -> str:

    name = re.sub(r'_\d{2}-[A-Za-z]{3}-\d{4}_\d{2}-\d{2}', '', folder_name)
    name = re.split(r'_\d{8}', name)[0]
    name = re.sub(r'-step\d+', '', name)
    name = name.replace("-", " ").lower()
    name = name.replace("pythia", "Pythia").replace("12b", "12B")
    name = name.replace("deduped", "Deduped").replace("duped", "Duped")
    return re.sub(r'\s+', ' ', name).strip()


def clean_model_name_short(label: str) -> str:

    l = label.lower()
    if "nf4bit" in l or "nf4" in l:
        return "NF4 (4-bit)"
    if "fp4bit" in l or "fp4" in l:
        return "FP4 (4-bit)"
    if "8bit" in l or "int8" in l:
        return "Int8 (8-bit)"
    return FP16_BASELINE_LABEL


def normalize_model_name(model_name: str) -> str:
    return model_name.replace(" DeDuped", "").replace(" Deduped", "").replace(" Duped", "")


def sort_models(models: list) -> list:
    norm_order = [normalize_model_name(m) for m in MODEL_ORDER]
    ordered, unordered = [], []
    for m in models:
        if normalize_model_name(m) in norm_order:
            ordered.append(m)
        else:
            unordered.append(m)
    ordered.sort(key=lambda m: norm_order.index(normalize_model_name(m))
                 if normalize_model_name(m) in norm_order else len(norm_order))
    return ordered + sorted(unordered)

def load_eval_data(base_dir: str) -> pd.DataFrame:
    data = []
    if not os.path.exists(base_dir):
        return pd.DataFrame()

    model_dirs = [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]

    for model_dir in model_dirs:
        full_model_path = os.path.join(base_dir, model_dir)
        model_label = clean_model_name_short(clean_model_label(model_dir))

        json_files = glob.glob(os.path.join(full_model_path, "results_*.json"))
        for target_file in json_files:
            try:
                with open(target_file, "r") as f:
                    results_json = json.load(f)
                if "results" not in results_json:
                    continue
                for task_key, (metric_key, display_name) in METRICS_CONFIG.items():
                    if task_key in results_json["results"]:
                        val = results_json["results"][task_key].get(metric_key)
                        if val is not None:
                            data.append({
                                "Model": model_label,
                                "Task":  display_name,
                                "Value": float(val),
                            })
            except Exception as e:
                print(f"  Warning – could not read {target_file}: {e}")

    return pd.DataFrame(data)


def build_wide_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    agg = df.groupby(["Model", "Task"])["Value"].mean().reset_index()
    wide = agg.pivot(index="Task", columns="Model", values="Value").reset_index()
    wide.columns.name = None
    return wide


def add_deviation_columns(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "Task" not in table.columns:
        return table
    if FP16_BASELINE_LABEL not in table.columns:
        return table

    tbl = table.copy()
    model_cols = [c for c in tbl.columns if c != "Task"]
    non_baseline_cols = [c for c in model_cols if c != FP16_BASELINE_LABEL]

    new_cols = {}
    for col in non_baseline_cols:
        def pct_dev(row, c=col):
            try:
                bv = float(row[FP16_BASELINE_LABEL])
                if bv == 0.0:
                    return pd.NA
                return round(((float(row[c]) - bv) / bv) * 100.0, 2)
            except Exception:
                return pd.NA
        new_cols[f"{col} (dev% vs baseline)"] = tbl.apply(pct_dev, axis=1)

    dev_df = pd.DataFrame(new_cols, index=tbl.index)

    interleaved = [FP16_BASELINE_LABEL]
    for col in non_baseline_cols:
        interleaved.append(col)
        dev_col = f"{col} (dev% vs baseline)"
        if dev_col in dev_df.columns:
            interleaved.append(dev_col)

    result = pd.concat([tbl[["Task"]], tbl[model_cols], dev_df], axis=1)
    final_cols = ["Task"] + interleaved
    final_cols = [c for c in final_cols if c in result.columns]
    return result[final_cols]


def sort_table_by_model(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "Task" not in table.columns:
        return table
    model_cols = [c for c in table.columns if c != "Task"]
    ordered = sort_models(model_cols)
    return table[["Task"] + ordered]

def build_and_write_table(base_dir: str, eval_suite: str, dataset_type: str,
                          out_dir: str) -> str | None:

    data_dir = os.path.join(base_dir, eval_suite, dataset_type)

    df = load_eval_data(data_dir)
    if df.empty:
        return None

    wide = build_wide_table(df)
    wide = sort_table_by_model(wide)

    score_cols = [c for c in wide.columns if c != "Task"]
    wide[score_cols] = wide[score_cols].round(4)

    wide = add_deviation_columns(wide)

    os.makedirs(out_dir, exist_ok=True)
    suite_slug = eval_suite.lower().replace(" ", "_")
    out_name = f"performance_comparison_{suite_slug}_{dataset_type}.csv"
    out_path = os.path.join(out_dir, out_name)
    wide.to_csv(out_path, index=False)
    return out_path


def main():
    args = parse_args()
    input_root = args.input_dir
    out_dir = args.output_dir

    if not os.path.exists(input_root):
        print(f"Input directory not found: {input_root}")
        return

    eval_suites = list(EVAL_SUITE_LABELS.keys())
    dataset_types = ["deduped", "duped"]

    for suite in eval_suites:
        for dataset_type in dataset_types:
            build_and_write_table(input_root, suite, dataset_type, out_dir)


if __name__ == "__main__":
    main()
