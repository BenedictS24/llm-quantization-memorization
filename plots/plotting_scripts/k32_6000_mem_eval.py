import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Generate plots from memorization evaluation results.")
    
    default_input_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "mem_eval_results"))
    
    parser.add_argument("--input_dir", type=str, default=default_input_dir,
                        help="Directory containing input JSONL file (default: ../../data/mem_eval_results relative to script)")
    parser.add_argument("--input_file", type=str, required=True,
                        help="Name of the input JSONL file")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save output plots (default: auto-determined based on input filename)")
    
    return parser.parse_args()

def determine_output_dir(input_file, script_dir):

    if 'deduped' in input_file.lower():
        subdir = 'deduped'
    elif 'duped' in input_file.lower():
        subdir = 'duped'
    else:
        subdir = 'deduped'
    
    return os.path.abspath(os.path.join(script_dir, "..", "mem_eval", subdir))

def clean_model_name(name):
    if "nf4bit" in name: return "NF4 (4-bit)"
    elif "fp4bit" in name: return "FP4 (4-bit)"
    elif "8bit" in name: return "Int8 (8-bit)"
    else: return "FP16 (Baseline)"

def load_data(path):
    if not os.path.exists(path):
        print(f"Error: File not found at {path}")
        return None
    
    data = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    df['Label'] = df['model_name'].apply(clean_model_name)
    
    if 'model_footprint_byte' in df.columns:
        df['model_footprint_gb'] = df['model_footprint_byte'] / (1024**3)
    if 'peak_gpu_memory_byte' in df.columns:
        df['peak_gpu_memory_gb'] = df['peak_gpu_memory_byte'] / (1024**3)
        
    return df

def generate_plots(df, output_dir, base_name):
    sns.set_theme(style="whitegrid")
    svg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "svg"))
    os.makedirs(svg_dir, exist_ok=True)
    model_order = ["FP16 (Baseline)", "Int8 (8-bit)", "NF4 (4-bit)", "FP4 (4-bit)"]
    palette = {
        "FP16 (Baseline)": "#ffb000", 
        "Int8 (8-bit)": "#fe6100", 
        "NF4 (4-bit)": "#dc267f", 
        "FP4 (4-bit)": "#785ef0"
    }
    markers = {
        "FP16 (Baseline)": "o",
        "Int8 (8-bit)": "s",
        "NF4 (4-bit)": "^",
        "FP4 (4-bit)": "D"
    }

    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    metrics = [
        ('overall_accuracy', 'Overall Accuracy'),
        ('exact_match_percentage', 'Verbatim Memorization %'),
        ('average_correct_tokens', 'Avg Correct Tokens'),
        ('average_successive_correct_tokens', 'Avg Successive Correct Tokens')
    ]
    
    axes_flat = axes1.flatten()
    for i, (col, title) in enumerate(metrics):
        sns.barplot(data=df, x='Label', y=col, hue='Label', order=model_order, palette=palette, ax=axes_flat[i], legend=False)
        axes_flat[i].set_title(title, fontsize=18, fontweight='bold')
        axes_flat[i].set_xlabel("", fontsize=14)
        axes_flat[i].tick_params(axis='both', labelsize=12)
        for container in axes_flat[i].containers:
            axes_flat[i].bar_label(container, fmt='%.3f', padding=3, fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_averages.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_averages.svg"), format="svg")

    plt.figure(figsize=(14, 8))
    for _, row in df.iterrows():
        dist_c = row['correct_token_distribution']
        x = np.arange(len(dist_c)) 
        plt.plot(x, dist_c, label=f"{row['Label']} (Total)", color=palette[row['Label']], marker=markers[row['Label']], alpha=0.8, markersize=6)
        
        dist_s = row['successive_token_distribution']
        plt.plot(x, dist_s, color=palette[row['Label']], linestyle='--', alpha=0.3, label=f"{row['Label']} (Successive)")

    plt.yscale('log')
    plt.title('Token Distribution Analysis (Log Scale)', fontsize=18, fontweight='bold')
    plt.xlabel('Number of Tokens Correct ($n$)', fontsize=14)
    plt.ylabel('Frequency (Count)', fontsize=14)
    legend = plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Model & Match Type")
    legend.get_title().set_fontsize(12)
    for text in legend.get_texts():
        text.set_fontsize(11)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_distribution_line_extended.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_distribution_line_extended.svg"), format="svg")

    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    unique_df = df.drop_duplicates('Label').copy()
    melted_vram = unique_df.melt(id_vars='Label', value_vars=['model_footprint_gb', 'peak_gpu_memory_gb'], 
                                   var_name='Metric', value_name='GB')
    sns.barplot(data=melted_vram, x='Label', y='GB', hue='Metric', order=model_order, ax=ax1, palette="muted")
    ax1.set_title('VRAM: Footprint vs Peak', fontweight='bold', fontsize=16)
    ax1.set_ylabel('GB', fontsize=14)
    ax1.tick_params(axis='both', labelsize=12)
    ax1.legend(fontsize=11)
    
    sns.barplot(data=df, x='Label', y='runtime_seconds', hue='Label', order=model_order, palette=palette, ax=ax2, legend=False)
    ax2.set_title('Total Runtime (Seconds)', fontweight='bold', fontsize=16)
    ax2.set_ylabel('Seconds', fontsize=14)
    ax2.tick_params(axis='both', labelsize=12)
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.0f s', padding=3, fontsize=12)

    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, f"{base_name}_resources.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_resources.svg"), format="svg")

    def get_paper_stats(row):
        dist = row['correct_token_distribution']
        total = row['sample_size']
        memorized = dist[32]
        unmemorized = sum(dist[0:4]) 
        return pd.Series({
            'Memorized %': (memorized / total) * 100,
            'Unmemorized %': (unmemorized / total) * 100
        })

    paper_eval = df.apply(get_paper_stats, axis=1)
    paper_df = pd.concat([df[['Label']], paper_eval], axis=1)
    paper_melted = paper_df.melt(id_vars='Label', var_name='Category', value_name='Percentage')
    
    plt.figure(figsize=(12, 7))
    ax4 = sns.barplot(
        data=paper_melted, 
        x='Category', 
        y='Percentage', 
        hue='Label', 
        hue_order=model_order, 
        palette=palette
    )
    
    plt.title('Memorization Evaluation (Per Paper Definitions)', fontsize=18, fontweight='bold')
    plt.ylabel('Percentage of Samples (%)', fontsize=14)
    plt.xlabel('Metric Category', fontsize=14)
    plt.ylim(0, 100)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    legend = plt.legend(title="Model")
    legend.get_title().set_fontsize(12)
    for text in legend.get_texts():
        text.set_fontsize(11)
    
    for container in ax4.containers:
        ax4.bar_label(container, fmt='%.1f%%', padding=3, fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_paper_eval.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_paper_eval.svg"), format="svg")

if __name__ == "__main__":
    args = parse_args()
    
    file_path = os.path.join(args.input_dir, args.input_file)
    
    if args.output_dir is None:
        script_dir = os.path.dirname(__file__)
        args.output_dir = determine_output_dir(args.input_file, script_dir)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    base_name = os.path.splitext(args.input_file)[0]
    
    data_df = load_data(file_path)
    if data_df is not None:
        generate_plots(data_df, args.output_dir, base_name)
        print(f"Analysis complete. Plots saved in '{args.output_dir}'")