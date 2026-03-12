import os
import json
import glob
import argparse
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Compare runtime (seconds) across models for k=32,6000 data.")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_input = os.path.join(repo_root, "data", "mem_eval_results")
    default_output = os.path.join(repo_root, "tables", "tables")
    parser.add_argument("--input_dir", type=str, default=default_input,
                        help="Root folder containing mem_eval_results (default: data/mem_eval_results)")
    parser.add_argument("--output_dir", type=str, default=default_output,
                        help="Directory to write comparison tables (default: <repo_root>/tables/tables)")
    return parser.parse_args()

def clean_model_name(name: str) -> str:
    name = name.lower()
    if "nf4bit" in name or "nf4" in name:
        return "NF4 (4-bit)"
    if "fp4bit" in name or "fp4" in name:
        return "FP4 (4-bit)"
    if "8bit" in name or "int8" in name:
        return "Int8 (8-bit)"
    return "FP16 (Baseline)"

def load_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "model_name" in df.columns:
        df["Label"] = df["model_name"].astype(str).apply(clean_model_name)
    return df

def summarize_by_model(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Label" not in df.columns:
        return pd.DataFrame()
    agg_dict = {}
    if "runtime_seconds" in df.columns:
        agg_dict["runtime_seconds"] = "median"
    if not agg_dict:
        return pd.DataFrame({"Model": sorted(df["Label"].unique())})
    grouped = df.groupby("Label").agg(agg_dict).reset_index()
    grouped = grouped.rename_axis(None)
    grouped = grouped.rename(columns={"Label": "Model"})
    return grouped

def compute_relative_to_baseline(table: pd.DataFrame, baseline_label: str = "FP16 (Baseline)") -> pd.DataFrame:
    tbl = table.copy()
    if "Model" not in tbl.columns:
        tbl["baseline_runtime_pct"] = pd.NA
        tbl["deviation_to_baseline_pct"] = pd.NA
        return tbl
    baseline_row = tbl[tbl["Model"] == baseline_label]
    if baseline_row.empty or pd.isna(baseline_row.iloc[0].get("runtime_seconds", pd.NA)):
        tbl["baseline_runtime_pct"] = pd.NA
        tbl["deviation_to_baseline_pct"] = pd.NA
        return tbl
    baseline_value = float(baseline_row.iloc[0]["runtime_seconds"])
    def pct_of_baseline(x):
        try:
            return (float(x) / baseline_value) * 100.0
        except Exception:
            return pd.NA
    def pct_dev(x):
        try:
            return ((float(x) - baseline_value) / baseline_value) * 100.0
        except Exception:
            return pd.NA
    tbl["baseline_runtime_pct"] = tbl["runtime_seconds"].apply(pct_of_baseline)
    tbl["deviation_to_baseline_pct"] = tbl["runtime_seconds"].apply(pct_dev)
    col_order = [
        "Model",
        "runtime_seconds",
        "baseline_runtime_pct",
        "deviation_to_baseline_pct"
    ]
    col_order = [c for c in col_order if c in tbl.columns]
    tbl = tbl[col_order]
    return tbl

def find_k32_6000_files(root_dir: str, subfolder: str) -> list:
    search_dir = os.path.join(root_dir, subfolder)
    pattern = os.path.join(search_dir, "**", "*k32*6000*.jsonl")
    files = glob.glob(pattern, recursive=True)
    if not files:
        pattern2 = os.path.join(search_dir, "**", "*k32*6000*.json*")
        files = glob.glob(pattern2, recursive=True)
    return sorted(files)

def build_and_write_table(input_root: str, subfolder: str, out_dir: str):
    files = find_k32_6000_files(input_root, subfolder)
    if not files:
        print(f"No files found for {subfolder} under {input_root}; skipping.")
        return None
    dfs = [load_jsonl(p) for p in files]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        print(f"No valid JSONL content for {subfolder}; skipping.")
        return None
    combined = pd.concat(dfs, ignore_index=True)
    summary = summarize_by_model(combined)
    summary = compute_relative_to_baseline(summary)
    if "runtime_seconds" in summary.columns:
        summary["runtime_seconds"] = summary["runtime_seconds"].round(2)
    if "baseline_runtime_pct" in summary.columns:
        summary["baseline_runtime_pct"] = summary["baseline_runtime_pct"].round(2)
    if "deviation_to_baseline_pct" in summary.columns:
        summary["deviation_to_baseline_pct"] = summary["deviation_to_baseline_pct"].round(2)
    os.makedirs(out_dir, exist_ok=True)
    base_name = f"runtime_comparison_{subfolder}_k32_6000.csv"
    out_path = os.path.join(out_dir, base_name)
    summary.to_csv(out_path, index=False)
    print(f"Wrote table: {out_path}")
    return out_path

def main():
    args = parse_args()
    input_root = args.input_dir
    out_dir = args.output_dir
    if not os.path.exists(input_root):
        print(f"Input directory not found: {input_root}")
        return
    for sub in ["deduped", "duped"]:
        build_and_write_table(input_root, sub, out_dir)

if __name__ == "__main__":
    main()
