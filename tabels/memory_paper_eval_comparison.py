import os
import json
import glob
import argparse
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Compare memorization evaluation (per paper definition) across models for k=32,6000 data.")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_input = os.path.join(repo_root, "data", "mem_eval_results")
    default_output = os.path.join(repo_root, "tabels", "tabels")
    parser.add_argument("--input_dir", type=str, default=default_input,
                        help="Root folder containing mem_eval_results (default: data/mem_eval_results)")
    parser.add_argument("--output_dir", type=str, default=default_output,
                        help="Directory to write comparison tables (default: <repo_root>/tabels/tabels)")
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

def summarize_paper_eval(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Label" not in df.columns or "correct_token_distribution" not in df.columns or "sample_size" not in df.columns:
        return pd.DataFrame()
    def paper_stats(row):
        dist = row["correct_token_distribution"]
        total = row["sample_size"]
        memorized = dist[32] if len(dist) > 32 else 0
        unmemorized = sum(dist[0:4]) if len(dist) > 3 else 0
        return pd.Series({
            "Memorized_pct": (memorized / total) * 100 if total else 0,
            "Unmemorized_pct": (unmemorized / total) * 100 if total else 0
        })
    stats = df.apply(paper_stats, axis=1)
    out = pd.concat([df[["Label"]], stats], axis=1)
    grouped = out.groupby("Label").median().reset_index()
    grouped = grouped.rename(columns={"Label": "Model", "Memorized_pct": "Memorized_pct (paper def)", "Unmemorized_pct": "Unmemorized_pct (paper def)"})
    return grouped

def compute_paper_eval_deviations(table: pd.DataFrame, baseline_label: str = "FP16 (Baseline)") -> pd.DataFrame:
    tbl = table.copy()
    if "Model" not in tbl.columns:
        return tbl
    
    baseline_row = tbl[tbl["Model"] == baseline_label]
    
    if not baseline_row.empty and not pd.isna(baseline_row.iloc[0].get("Memorized_pct (paper def)", pd.NA)):
        base_mem = float(baseline_row.iloc[0]["Memorized_pct (paper def)"])
        def pct_dev_mem(x):
            try:
                if base_mem == 0: return pd.NA
                return ((float(x) - base_mem) / base_mem) * 100.0
            except Exception:
                return pd.NA
        tbl["Memorized_deviation_pct"] = tbl["Memorized_pct (paper def)"].apply(pct_dev_mem)
    else:
        tbl["Memorized_deviation_pct"] = pd.NA

    if not baseline_row.empty and not pd.isna(baseline_row.iloc[0].get("Unmemorized_pct (paper def)", pd.NA)):
        base_unmem = float(baseline_row.iloc[0]["Unmemorized_pct (paper def)"])
        def pct_dev_unmem(x):
            try:
                if base_unmem == 0: return pd.NA
                return ((float(x) - base_unmem) / base_unmem) * 100.0
            except Exception:
                return pd.NA
        tbl["Unmemorized_deviation_pct"] = tbl["Unmemorized_pct (paper def)"].apply(pct_dev_unmem)
    else:
        tbl["Unmemorized_deviation_pct"] = pd.NA

    cols = [
        "Model", 
        "Memorized_pct (paper def)", "Memorized_deviation_pct",
        "Unmemorized_pct (paper def)", "Unmemorized_deviation_pct"
    ]
    existing_cols = [c for c in tbl.columns if c not in cols]
    final_cols = [c for c in cols if c in tbl.columns] + existing_cols
    tbl = tbl[final_cols]
    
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
    summary = summarize_paper_eval(combined)
    summary = compute_paper_eval_deviations(summary)  
    
    if "Model" in summary.columns:
        prefix = "Deduped " if "deduped" in subfolder.lower() else "Duped " if "duped" in subfolder.lower() else ""
        summary["Model"] = prefix + summary["Model"]

    for col in ["Memorized_pct (paper def)", "Memorized_deviation_pct", "Unmemorized_pct (paper def)", "Unmemorized_deviation_pct"]:
        if col in summary.columns:
            summary[col] = summary[col].round(2)
    os.makedirs(out_dir, exist_ok=True)
    base_name = f"memory_paper_eval_comparison_{subfolder}_k32_6000.csv"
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
