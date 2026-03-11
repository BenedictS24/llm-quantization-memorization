import os
import json
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
import argparse
from datetime import datetime

def parse_args():
    parser = argparse.ArgumentParser(description="Generate performance evaluation plots from model evaluation results.")
    
    parser.add_argument("--dataset_type", type=str, default="deduped", choices=["deduped", "duped"],
                        help="Dataset type to process: 'deduped' or 'duped' (default: deduped)")
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Directory containing model evaluation results (default: auto-determined based on dataset_type)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save output plots (default: auto-determined based on dataset_type)")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Path to save CSV of aggregated results (default: model_eval_scores_<timestamp>.csv in input_dir)")
    
    args = parser.parse_args()
    
    script_dir = os.path.dirname(__file__)
    if args.input_dir is None:
        args.input_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "data", "perf_eval_results", args.dataset_type))
    if args.output_dir is None:
        args.output_dir = os.path.abspath(os.path.join(script_dir, "..", "perf_eval", args.dataset_type))
    
    return args

COLOR_MAP = {
    "baseline": "#ffb000",
    "8bit": "#fe6100",
    "nf4": "#dc267f",
    "fp4": "#785ef0"
}

MARKER_MAP = {
    "baseline": "o",
    "8bit": "s",
    "nf4": "^",
    "fp4": "D"
}


MODEL_ORDER = [
    "Pythia 12B",
    "Pythia 12B 8bit",
    "Pythia 12B nf4bit",
    "Pythia 12B fp4bit"
]

METRICS_CONFIG = {
    "arc_challenge": ("acc_norm,none", "ARC Challenge (Acc Norm)"),
    "gsm8k": ("exact_match,flexible-extract", "GSM8K (Exact Match)"),
    "hellaswag": ("acc_norm,none", "Hellaswag (Acc Norm)"),
    "mmlu": ("acc,none", "MMLU (Avg Acc)"),
    "truthfulqa_mc2": ("acc,none", "TruthfulQA MC2 (Acc)"),
    "winogrande": ("acc,none", "Winogrande (Acc)"),
    "asdiv": ("acc,none", "ASDiv (Acc)"),
    "gsm8k_cot": ("exact_match,flexible-extract", "GSM8K CoT (Exact Match)"),

    "lambada_openai": ("acc,none", "LAMBADA OpenAI (Acc)"),
    "piqa": ("acc_norm,none", "PIQA (Acc Norm)"),
    "arc_easy": ("acc_norm,none", "ARC Easy (Acc Norm)"),
    "sciq": ("acc_norm,none", "SciQ (Acc Norm)")

}

TASK_ORDER = [config[1] for config in METRICS_CONFIG.values()]

SVG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "svg"))

def clean_model_label(folder_name):
    name = re.sub(r'_\d{2}-[A-Za-z]{3}-\d{4}_\d{2}-\d{2}', '', folder_name)
    name = re.split(r'_\d{8}', name)[0]
    name = re.sub(r'-step\d+', '', name)
    name = name.replace("-", " ").lower()
    name = name.replace("pythia", "Pythia").replace("12b", "12B")
    name = name.replace("deduped", "Deduped").replace("duped", "Duped")
    return re.sub(r'\s+', ' ', name).strip()

def get_palette_for_df(df):
    palette = {}
    for model in df['Model'].unique():
        m_lower = model.lower()
        if "8bit" in m_lower: palette[model] = COLOR_MAP["8bit"]
        elif "nf4" in m_lower: palette[model] = COLOR_MAP["nf4"]
        elif "fp4" in m_lower: palette[model] = COLOR_MAP["fp4"]
        else: palette[model] = COLOR_MAP["baseline"]
    return palette

def get_markers_for_df(df):
    markers = {}
    for model in df['Model'].unique():
        m_lower = model.lower()
        if "8bit" in m_lower: markers[model] = MARKER_MAP["8bit"]
        elif "nf4" in m_lower: markers[model] = MARKER_MAP["nf4"]
        elif "fp4" in m_lower: markers[model] = MARKER_MAP["fp4"]
        else: markers[model] = MARKER_MAP["baseline"]
    return markers

def normalize_model_name(model_name):
    name = model_name.replace(' DeDuped', '').replace(' Deduped', '').replace(' Duped', '')
    return name

def sort_models_by_order(df):
    models_in_data = df['Model'].unique()
    
    model_mapping = {normalize_model_name(m): m for m in models_in_data}
    
    ordered_models = []
    for pattern in MODEL_ORDER:
        normalized_pattern = normalize_model_name(pattern)
        if normalized_pattern in model_mapping:
            ordered_models.append(model_mapping[normalized_pattern])
    
    unordered_models = sorted([m for m in models_in_data if normalize_model_name(m) not in [normalize_model_name(p) for p in MODEL_ORDER]])
    final_order = ordered_models + unordered_models
    
    df['Model'] = pd.Categorical(df['Model'], categories=final_order, ordered=True)
    return df.sort_values('Model')

def load_eval_data(base_dir):
    data = []
    if not os.path.exists(base_dir): return pd.DataFrame()
    model_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    for model_dir in model_dirs:
        full_model_path = os.path.join(base_dir, model_dir)
        model_label = clean_model_label(model_dir)
        json_files = glob.glob(os.path.join(full_model_path, "results_*.json"))
        for target_file in json_files:
            try:
                with open(target_file, 'r') as f:
                    results_json = json.load(f)
                if "results" in results_json:
                    for task_key, (metric_key, display_name) in METRICS_CONFIG.items():
                        if task_key in results_json["results"]:
                            val = results_json["results"][task_key].get(metric_key)
                            if val is not None:
                                data.append({"Model": model_label, "Task": display_name, "Value": float(val)})
            except Exception as e:
                print(f"Error reading {target_file}: {e}")
    return pd.DataFrame(data)

def plot_comparison(df, output_dir):
    if df.empty: return
    sns.set_theme(style="whitegrid", rc={"font.size":13})
    current_palette = get_palette_for_df(df)
    
    available_tasks = [t for t in TASK_ORDER if t in df['Task'].unique()]
    num_tasks = len(available_tasks)
    
    fig, axes = plt.subplots(1, num_tasks, figsize=(5 * num_tasks, 6))
    if num_tasks == 1: axes = [axes]

    df = sort_models_by_order(df)

    for ax, task in zip(axes, available_tasks):
        task_data = df[df['Task'] == task]
        sns.barplot(
            data=task_data, x="Model", y="Value", hue="Model",
            ax=ax, palette=current_palette, legend=False
        )
        ax.set_title(task, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel("", fontsize=13)
        ax.set_ylabel('Value', fontsize=13)
        ax.tick_params(axis='both', labelsize=12)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        for container in ax.containers:
            ax.bar_label(container, fmt='%.4f', padding=3, fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_eval_comparison.pdf'), bbox_inches='tight', format="pdf")
    os.makedirs(SVG_DIR, exist_ok=True)
    plt.savefig(os.path.join(SVG_DIR, 'model_eval_comparison.svg'), bbox_inches='tight', format="svg")
    plt.close()

def plot_relative_comparison(df, output_dir):
    if df.empty: return
    df_agg = df.groupby(['Model', 'Task'], observed=True)['Value'].mean().reset_index()
    models = sorted(df_agg['Model'].unique())
    baseline_model = next((m for m in models if "bit" not in m.lower()), models[0])
    
    pivot_df = df_agg.pivot(index='Task', columns='Model', values='Value')
    rel_df = (pivot_df.div(pivot_df[baseline_model], axis=0) - 1) * 100
    
    plot_df = rel_df.reset_index().melt(id_vars='Task', var_name='Model', value_name='RelDiff')
    plot_df = plot_df[plot_df['Model'] != baseline_model]
    
    available_tasks = [t for t in TASK_ORDER if t in plot_df['Task'].unique()]
    plot_df['Task'] = pd.Categorical(plot_df['Task'], categories=available_tasks, ordered=True)
    plot_df = plot_df.sort_values('Task')

    if plot_df.empty: return

    current_palette = get_palette_for_df(df)
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(data=plot_df, x='Task', y='RelDiff', hue='Model', palette=current_palette)
    
    plt.axhline(0, color='black', linewidth=1.5, linestyle='--')
    plt.title(f'Relative Performance Change (Baseline: {baseline_model})', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('Percentage Difference (%)', fontsize=14)
    plt.xlabel('Task', fontsize=14)
    plt.xticks(rotation=15, fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Comparison Models", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12, title_fontsize=13)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_eval_relative_diff.pdf'), bbox_inches='tight', format="pdf")
    os.makedirs(SVG_DIR, exist_ok=True)
    plt.savefig(os.path.join(SVG_DIR, 'model_eval_relative_diff.svg'), bbox_inches='tight', format="svg")
    plt.close()

def plot_absolute_comparison(df, output_dir):
    if df.empty: return
    df_agg = df.groupby(['Model', 'Task'], observed=True)['Value'].mean().reset_index()
    models = sorted(df_agg['Model'].unique())
    baseline_model = next((m for m in models if "bit" not in m.lower()), models[0])
    
    pivot_df = df_agg.pivot(index='Task', columns='Model', values='Value')
    abs_df = pivot_df.sub(pivot_df[baseline_model], axis=0)
    
    plot_df = abs_df.reset_index().melt(id_vars='Task', var_name='Model', value_name='AbsDiff')
    plot_df = plot_df[plot_df['Model'] != baseline_model]
    
    available_tasks = [t for t in TASK_ORDER if t in plot_df['Task'].unique()]
    plot_df['Task'] = pd.Categorical(plot_df['Task'], categories=available_tasks, ordered=True)
    plot_df = plot_df.sort_values('Task')

    if plot_df.empty: return

    current_palette = get_palette_for_df(df)
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(data=plot_df, x='Task', y='AbsDiff', hue='Model', palette=current_palette)
    
    plt.axhline(0, color='black', linewidth=1.5, linestyle='--')
    plt.title(f'Absolute Performance Difference (Baseline: {baseline_model})', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('Absolute Difference', fontsize=14)
    plt.xlabel('Task', fontsize=14)
    plt.xticks(rotation=15, fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Comparison Models", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12, title_fontsize=13)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f', padding=3, fontsize=11)

    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, 'model_eval_absolute_diff.pdf'), bbox_inches='tight', format="pdf")
    os.makedirs(SVG_DIR, exist_ok=True)
    plt.savefig(os.path.join(SVG_DIR, 'model_eval_absolute_diff.svg'), bbox_inches='tight', format="svg")
    plt.close()

def plot_normalized_comparison(df, output_dir):
    if df.empty: return
    
    sns.set_theme(style="whitegrid", rc={"font.size":13})
    current_palette = get_palette_for_df(df)
    
    available_tasks = [t for t in TASK_ORDER if t in df['Task'].unique()]
    num_tasks = len(available_tasks)
    
    fig, axes = plt.subplots(1, num_tasks, figsize=(5 * num_tasks, 6))
    if num_tasks == 1: axes = [axes]

    df = sort_models_by_order(df)

    for ax, task in zip(axes, available_tasks):
        task_data = df[df['Task'] == task]
        sns.barplot(
            data=task_data, x="Model", y="Value", hue="Model",
            ax=ax, palette=current_palette, legend=False
        )
        ax.set_title(task, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel("", fontsize=13)
        ax.set_ylabel("Score (0-1 scale)", fontsize=13)
        ax.tick_params(axis='both', labelsize=12)
        ax.set_ylim(0, 1)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        for container in ax.containers:
            ax.bar_label(container, fmt='%.4f', padding=3, fontsize=11)

    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, 'model_eval_comparison_normalized.pdf'), bbox_inches='tight', format="pdf")
    os.makedirs(SVG_DIR, exist_ok=True)
    plt.savefig(os.path.join(SVG_DIR, 'model_eval_comparison_normalized.svg'), bbox_inches='tight', format="svg")
    plt.close()

def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.output_csv:
        output_csv = args.output_csv
    else:
        timestamp = datetime.now().strftime("%d-%b-%Y_%H-%M")
        output_csv = os.path.join(args.input_dir, f'model_eval_scores_{timestamp}.csv')
    
    print(f"Loading Model Eval Data from: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Output CSV: {output_csv}")
    
    df = load_eval_data(args.input_dir)
    if not df.empty:

        plot_comparison(df, args.output_dir)
        print(f"Saved comparison plot to {os.path.join(args.output_dir, 'model_eval_comparison.png')}")
        
        plot_relative_comparison(df, args.output_dir)
        print(f"Saved relative diff plot to {os.path.join(args.output_dir, 'model_eval_relative_diff.png')}")
        
        plot_absolute_comparison(df, args.output_dir)
        print(f"Saved absolute diff plot to {os.path.join(args.output_dir, 'model_eval_absolute_diff.png')}")
        
        plot_normalized_comparison(df, args.output_dir)
        print(f"Saved normalized plot to {os.path.join(args.output_dir, 'model_eval_comparison_normalized.png')}")
    else:
        print("No data found.")

if __name__ == "__main__":
    main()