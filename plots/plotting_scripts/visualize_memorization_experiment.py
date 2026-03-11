import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Generate comprehensive plots from memorization evaluation results.")
    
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
    if "nf4bit" in name: return "NF4 (4-bit Normal Float)"
    elif "fp4bit" in name: return "FP4 (4-bit Float)"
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
    
    os.makedirs(output_dir, exist_ok=True)
    svg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "svg"))
    os.makedirs(svg_dir, exist_ok=True)

    model_order = ["FP16 (Baseline)", "Int8 (8-bit)", "NF4 (4-bit Normal Float)", "FP4 (4-bit Float)"]
    palette = {
        "FP16 (Baseline)": "#ffb000", 
        "Int8 (8-bit)": "#fe6100", 
        "NF4 (4-bit Normal Float)": "#dc267f", 
        "FP4 (4-bit Float)": "#785ef0"
    }
    markers = {
        "FP16 (Baseline)": "o",
        "Int8 (8-bit)": "s",
        "NF4 (4-bit Normal Float)": "^",
        "FP4 (4-bit Float)": "D"
    }

    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    axes_flat = axes1.flatten()
    
    metrics = [
        ('overall_accuracy', 'Memorization Accuracy'),
        ('exact_match_percentage', 'Verbatim Memorization %'),
        ('average_successive_correct_tokens', 'Avg Successive Correct Tokens'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]
    
    for i, (col, title) in enumerate(metrics):
        ax = axes_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Label', style='Label', markers=markers,
                     palette=palette, hue_order=model_order, style_order=model_order, ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=24, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.set_ylabel(title, fontsize=20)
        ax.tick_params(axis='both', labelsize=16)

        ax.get_legend().remove()
        
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
                ncol=4, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(os.path.join(output_dir, f"{base_name}_performance.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_performance.svg"), format="svg", bbox_inches='tight')

    fig2, axes2 = plt.subplots(3, 1, figsize=(10, 18))

    sns.lineplot(data=df, x='k', y='runtime_seconds', hue='Label', style='Label', markers=markers,
                 palette=palette, hue_order=model_order, style_order=model_order, ax=axes2[0], linewidth=2.5)
    axes2[0].set_title('Runtime (Seconds) per Prefix Length (k)', fontsize=18, fontweight='bold')
    axes2[0].set_xlabel('Prefix Length (k)', fontsize=14)
    axes2[0].set_ylabel('Runtime (Seconds)', fontsize=14)
    axes2[0].tick_params(axis='both', labelsize=12)
    axes2[0].get_legend().remove()

    unique_df = df.drop_duplicates('Label').copy()
    unique_df['Label'] = pd.Categorical(unique_df['Label'], categories=model_order, ordered=True)
    melted_vram = unique_df.melt(id_vars='Label', value_vars=['model_footprint_gb', 'peak_gpu_memory_gb'], 
                                 var_name='Metric', value_name='GB')
    sns.barplot(data=melted_vram, x='Label', y='GB', hue='Metric', ax=axes2[1], palette="muted")
    axes2[1].set_title('VRAM Comparison: Static Footprint vs. Peak Memory', fontsize=18, fontweight='bold')
    axes2[1].set_ylabel('GB', fontsize=14)
    axes2[1].tick_params(axis='both', labelsize=12)
    axes2[1].legend(fontsize=11, title_fontsize=12)
    for container in axes2[1].containers:
        axes2[1].bar_label(container, fmt='%.2f GB', padding=3, fontsize=12)

    avg_runtime = df.groupby('Label')['runtime_seconds'].mean().reindex(model_order).reset_index()
    sns.barplot(data=avg_runtime, x='Label', y='runtime_seconds', hue='Label', palette=palette, ax=axes2[2], legend=False)
    axes2[2].set_title('Average Runtime per Model (Across all k)', fontsize=18, fontweight='bold')
    axes2[2].set_ylabel('Runtime (Seconds)', fontsize=14)
    axes2[2].tick_params(axis='both', labelsize=12)
    for container in axes2[2].containers:
        axes2[2].bar_label(container, fmt='%.1f s', padding=3, fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_efficiency.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_efficiency.svg"), format="svg")

    fig3, axes3 = plt.subplots(2, 1, figsize=(10, 10))
    stds = [
        ('accuracy_standard_deviation', 'Accuracy Std Deviation - Average Correct Tokens % STDEV'),
        ('successive_correct_standard_deviation', 'Successive Tokens Std Deviation')
    ]
    
    for i, (col, title) in enumerate(stds):
        sns.lineplot(data=df, x='k', y=col, hue='Label', style='Label', markers=markers,
                     palette=palette, hue_order=model_order, style_order=model_order, ax=axes3[i], linewidth=2.5)
        axes3[i].set_title(title, fontsize=18, fontweight='bold')
        axes3[i].set_xlabel('Prefix Length (k)', fontsize=14)
        axes3[i].set_ylabel(title, fontsize=14)
        if i > 0: axes3[i].get_legend().remove()
        else:
            axes3[i].legend(fontsize=11, title_fontsize=12)
        
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, f"{base_name}_variability.pdf"), format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_variability.svg"), format="svg")

    baseline_df = df[df['Label'] == "FP16 (Baseline)"].set_index('k')
    relative_data = []
    
    metrics_to_compare = [
        ('overall_accuracy', 'Relative Memorization Accuracy'),
        ('exact_match_percentage', 'Relative Verbatim Memorization %'),
        ('average_successive_correct_tokens', 'Relative Avg Successive Tokens'),
        ('accuracy_standard_deviation', 'Relative Mem. Accuracy Std Dev')
    ]
    
    for label in model_order:
        if label == "FP16 (Baseline)": continue
        
        model_subset = df[df['Label'] == label].set_index('k')
        
        for k in model_subset.index:
            if k in baseline_df.index:
                for col, name in metrics_to_compare:
                    base_val = baseline_df.loc[k, col]
                    mod_val = model_subset.loc[k, col]
                    
                    if base_val != 0:
                        rel_diff = ((mod_val - base_val) / base_val) * 100
                    else:
                        rel_diff = 0
                        
                    relative_data.append({
                        'k': k,
                        'Label': label,
                        'Metric': name,
                        'Relative Diff (%)': rel_diff
                    })

    rel_df = pd.DataFrame(relative_data)
    fig4, axes4 = plt.subplots(2, 2, figsize=(16, 12))
    axes4_flat = axes4.flatten()
    rel_model_order = model_order[1:]
    rel_markers = {k: v for k, v in markers.items() if k != "FP16 (Baseline)"}

    for i, (col, name) in enumerate(metrics_to_compare):
        ax = axes4_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Label', style='Label', markers=rel_markers,
                     palette=palette, hue_order=rel_model_order, style_order=rel_model_order, ax=ax,
                     linewidth=2.5, markersize=10)
        
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(f'{name} vs. Baseline', fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

    handles, labels = axes4_flat[0].get_legend_handles_labels()
    fig4.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
                ncol=4, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)

    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_diff.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_diff.svg"), format="svg", bbox_inches='tight')

    fig5, axes5 = plt.subplots(1, 2, figsize=(13, 6))
    axes5_flat = axes5.flatten()

    metrics_acc_std = [
        ('overall_accuracy', 'Memorization Accuracy'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]

    for i, (col, title) in enumerate(metrics_acc_std):
        ax = axes5_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Label', style='Label', markers=markers,
                     palette=palette, hue_order=model_order, style_order=model_order,
                     ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=22, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=18)
        ax.set_ylabel(title, fontsize=18)
        ax.tick_params(axis='both', labelsize=14)
        ax.get_legend().remove()

    handles, labels = axes5_flat[0].get_legend_handles_labels()
    fig5.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                ncol=2, fontsize=16, title='Model', title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.27)

    plt.savefig(os.path.join(output_dir, f"{base_name}_acc_std.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_acc_std.svg"), format="svg", bbox_inches='tight')

    fig6, axes6 = plt.subplots(1, 2, figsize=(13, 6))
    axes6_flat = axes6.flatten()

    metrics_verb_std = [
        ('exact_match_percentage', 'Verbatim Memorization %'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]

    for i, (col, title) in enumerate(metrics_verb_std):
        ax = axes6_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Label', style='Label', markers=markers,
                     palette=palette, hue_order=model_order, style_order=model_order, ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=24, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.set_ylabel(title, fontsize=20)
        ax.tick_params(axis='both', labelsize=16)

        for label in df['Label'].unique():
            subset = df[df['Label'] == label]
            if subset.empty: continue

            min_k = subset['k'].min()
            max_k = subset['k'].max()
            val_at_min_k = subset.loc[subset['k'] == min_k, col].values[0]
            val_at_max_k = subset.loc[subset['k'] == max_k, col].values[0]

            min_val = subset[col].min()
            max_val = subset[col].max()
            k_at_min_val = subset.loc[subset[col] == min_val, 'k'].values[0]
            k_at_max_val = subset.loc[subset[col] == max_val, 'k'].values[0]

            points_to_annotate = {}

            points_to_annotate[min_k] = (val_at_min_k, [])
            points_to_annotate[max_k] = (val_at_max_k, [])

            if k_at_min_val not in points_to_annotate:
                points_to_annotate[k_at_min_val] = (min_val, [])
            if "(min)" not in points_to_annotate[k_at_min_val][1]:
                points_to_annotate[k_at_min_val][1].append("(min)")

            if k_at_max_val not in points_to_annotate:
                points_to_annotate[k_at_max_val] = (max_val, [])
            if "(max)" not in points_to_annotate[k_at_max_val][1]:
                points_to_annotate[k_at_max_val][1].append("(max)")

            for k_val, (y_val, suffixes) in points_to_annotate.items():
                suffix_str = " " + " ".join(suffixes) if suffixes else ""
                text_label = f"{y_val:.2f}{suffix_str}"

                ha = 'center'
                va = 'bottom'
                if k_val == min_k: ha = 'right'
                elif k_val == max_k: ha = 'left'

                ax.text(k_val, y_val, text_label, fontsize=14, fontweight='bold',
                        ha=ha, va=va, color=palette.get(label, 'black'))

        ax.get_legend().remove()

    handles, labels = axes6_flat[0].get_legend_handles_labels()
    fig6.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.27)

    plt.savefig(os.path.join(output_dir, f"{base_name}_verbatim_std.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_verbatim_std.svg"), format="svg", bbox_inches='tight')

    fig7, axes7 = plt.subplots(1, 2, figsize=(13, 6))
    axes7_flat = axes7.flatten()

    metrics_rel_acc_std = [
        ('Relative Memorization Accuracy', 'Relative Memorization Accuracy vs. Baseline'),
        ('Relative Mem. Accuracy Std Dev', 'Relative Mem. Accuracy Std Dev vs. Baseline')
    ]

    for i, (name, plot_title) in enumerate(metrics_rel_acc_std):
        ax = axes7_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Label', style='Label', markers=rel_markers,
                     palette=palette, hue_order=rel_model_order, style_order=rel_model_order, ax=ax,
                     linewidth=2.5, markersize=10)
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(plot_title, fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

        for label in subset['Label'].unique():
            label_subset = subset[subset['Label'] == label]
            if label_subset.empty: continue
            min_k = label_subset['k'].min()
            max_k = label_subset['k'].max()
            val_at_min_k = label_subset.loc[label_subset['k'] == min_k, 'Relative Diff (%)'].values[0]
            val_at_max_k = label_subset.loc[label_subset['k'] == max_k, 'Relative Diff (%)'].values[0]
            min_val = label_subset['Relative Diff (%)'].min()
            max_val = label_subset['Relative Diff (%)'].max()
            k_at_min_val = label_subset.loc[label_subset['Relative Diff (%)'] == min_val, 'k'].values[0]
            k_at_max_val = label_subset.loc[label_subset['Relative Diff (%)'] == max_val, 'k'].values[0]
            points_to_annotate = {}
            points_to_annotate[min_k] = (val_at_min_k, [])
            points_to_annotate[max_k] = (val_at_max_k, [])
            if k_at_min_val not in points_to_annotate:
                points_to_annotate[k_at_min_val] = (min_val, [])
            if "(min)" not in points_to_annotate[k_at_min_val][1]:
                points_to_annotate[k_at_min_val][1].append("(min)")
            if k_at_max_val not in points_to_annotate:
                points_to_annotate[k_at_max_val] = (max_val, [])
            if "(max)" not in points_to_annotate[k_at_max_val][1]:
                points_to_annotate[k_at_max_val][1].append("(max)")
            for k_val, (y_val, suffixes) in points_to_annotate.items():
                suffix_str = " " + " ".join(suffixes) if suffixes else ""
                text_label = f"{y_val:.2f}%{suffix_str}"
                ha = 'center'
                if k_val == min_k: ha = 'right'
                elif k_val == max_k: ha = 'left'
                ax.text(k_val, y_val, text_label, fontsize=9, fontweight='bold',
                        ha=ha, va='bottom', color=palette.get(label, 'black'))

    handles, labels = axes7_flat[0].get_legend_handles_labels()
    fig7.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.27)
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_acc_std.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_acc_std.svg"), format="svg", bbox_inches='tight')

    fig8, axes8 = plt.subplots(1, 2, figsize=(13, 6))
    axes8_flat = axes8.flatten()

    metrics_rel_verb_std = [
        ('Relative Verbatim Memorization %', 'Relative Verbatim Memorization % vs. Baseline'),
        ('Relative Mem. Accuracy Std Dev', 'Relative Mem. Accuracy Std Dev vs. Baseline')
    ]

    for i, (name, plot_title) in enumerate(metrics_rel_verb_std):
        ax = axes8_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Label', style='Label', markers=rel_markers,
                     palette=palette, hue_order=rel_model_order, style_order=rel_model_order, ax=ax,
                     linewidth=2.5, markersize=10)
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(plot_title, fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

        for label in subset['Label'].unique():
            label_subset = subset[subset['Label'] == label]
            if label_subset.empty: continue
            min_k = label_subset['k'].min()
            max_k = label_subset['k'].max()
            val_at_min_k = label_subset.loc[label_subset['k'] == min_k, 'Relative Diff (%)'].values[0]
            val_at_max_k = label_subset.loc[label_subset['k'] == max_k, 'Relative Diff (%)'].values[0]
            min_val = label_subset['Relative Diff (%)'].min()
            max_val = label_subset['Relative Diff (%)'].max()
            k_at_min_val = label_subset.loc[label_subset['Relative Diff (%)'] == min_val, 'k'].values[0]
            k_at_max_val = label_subset.loc[label_subset['Relative Diff (%)'] == max_val, 'k'].values[0]
            points_to_annotate = {}
            points_to_annotate[min_k] = (val_at_min_k, [])
            points_to_annotate[max_k] = (val_at_max_k, [])
            if k_at_min_val not in points_to_annotate:
                points_to_annotate[k_at_min_val] = (min_val, [])
            if "(min)" not in points_to_annotate[k_at_min_val][1]:
                points_to_annotate[k_at_min_val][1].append("(min)")
            if k_at_max_val not in points_to_annotate:
                points_to_annotate[k_at_max_val] = (max_val, [])
            if "(max)" not in points_to_annotate[k_at_max_val][1]:
                points_to_annotate[k_at_max_val][1].append("(max)")
            for k_val, (y_val, suffixes) in points_to_annotate.items():
                suffix_str = " " + " ".join(suffixes) if suffixes else ""
                text_label = f"{y_val:.2f}%{suffix_str}"
                ha = 'center'
                if k_val == min_k: ha = 'right'
                elif k_val == max_k: ha = 'left'
                ax.text(k_val, y_val, text_label, fontsize=9, fontweight='bold',
                        ha=ha, va='bottom', color=palette.get(label, 'black'))

    handles, labels = axes8_flat[0].get_legend_handles_labels()
    fig8.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.27)
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_verbatim_std.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_verbatim_std.svg"), format="svg", bbox_inches='tight')

    fig_acc_only, ax_acc_only = plt.subplots(figsize=(10, 7))
    for label in model_order:
        subset = df[df['Label'] == label].sort_values('k')
        ax_acc_only.plot(
            subset['k'],
            subset['overall_accuracy'],
            marker=markers[label],
            color=palette[label],
            linewidth=2.5,
            markersize=8,
            label=label
        )
    ax_acc_only.set_title('Memorization Accuracy', fontsize=22, fontweight='bold')
    ax_acc_only.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_acc_only.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_acc_only.tick_params(axis='both', labelsize=14)
    ax_acc_only.legend(fontsize=18, title='Model', title_fontsize=20)
    ax_acc_only.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_only.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_only.svg"), format="svg", bbox_inches='tight')

    fig_rel_acc, ax_rel_acc = plt.subplots(figsize=(10, 7))
    subset_rel_acc = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    for label in rel_model_order:
        ls = subset_rel_acc[subset_rel_acc['Label'] == label].sort_values('k')
        ax_rel_acc.plot(
            ls['k'], ls['Relative Diff (%)'],
            marker=rel_markers[label],
            color=palette[label],
            linewidth=2.5,
            markersize=8,
            label=label
        )
    ax_rel_acc.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_rel_acc.set_title('Relative Memorization Accuracy vs. Baseline', fontsize=20, fontweight='bold')
    ax_rel_acc.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_rel_acc.set_ylabel('Difference (%)', fontsize=18)
    ax_rel_acc.tick_params(axis='both', labelsize=14)
    ax_rel_acc.legend(fontsize=18, title='Model', title_fontsize=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_accuracy_only.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_accuracy_only.svg"), format="svg", bbox_inches='tight')

    fig_acc, ax_acc = plt.subplots(figsize=(10, 7))
    for label in model_order:
        subset = df[df['Label'] == label].sort_values('k')
        ax_acc.fill_between(
            subset['k'],
            subset['overall_accuracy'] - subset['accuracy_standard_deviation'],
            subset['overall_accuracy'] + subset['accuracy_standard_deviation'],
            color=palette[label],
            alpha=0.2,
            label=f"{label} (±Std Dev)"
        )
        ax_acc.plot(
            subset['k'],
            subset['overall_accuracy'],
            marker=markers[label],
            color=palette[label],
            linewidth=2.5,
            markersize=8,
            label=label
        )
    ax_acc.set_title('Memorization Accuracy with Std Dev', fontsize=22, fontweight='bold')
    ax_acc.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_acc.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_acc.tick_params(axis='both', labelsize=14)
    ax_acc.legend(fontsize=18, title='Model', title_fontsize=20, ncol=2)
    ax_acc.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_confbar.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_confbar.svg"), format="svg", bbox_inches='tight')

    fig_comb, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 6))

    for label in model_order:
        subset = df[df['Label'] == label].sort_values('k')
        ax_l.plot(
            subset['k'], subset['overall_accuracy'],
            marker=markers[label], color=palette[label],
            linewidth=2.5, markersize=8, label=label
        )
    ax_l.set_title('Memorization Accuracy', fontsize=22, fontweight='bold')
    ax_l.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_l.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_l.tick_params(axis='both', labelsize=14)
    ax_l.set_ylim(bottom=0)

    subset_rel = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    for label in rel_model_order:
        ls = subset_rel[subset_rel['Label'] == label].sort_values('k')
        ax_r.plot(
            ls['k'], ls['Relative Diff (%)'],
            marker=rel_markers[label], color=palette[label],
            linewidth=2.5, markersize=8, label=label
        )
    ax_r.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_r.set_title('Relative Memorization Accuracy vs. Baseline', fontsize=20, fontweight='bold')
    ax_r.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_r.set_ylabel('Difference (%)', fontsize=18)
    ax_r.tick_params(axis='both', labelsize=14)

    handles, labels = ax_l.get_legend_handles_labels()
    fig_comb.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08),
                    ncol=2, fontsize=16, title='Model', title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.27)
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_and_relative.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_and_relative.svg"), format="svg", bbox_inches='tight')

    fig_trio, axes_trio = plt.subplots(2, 2, figsize=(16, 10))

    ax_tl = axes_trio[0, 0]
    sns.lineplot(data=df, x='k', y='overall_accuracy', hue='Label', style='Label', markers=markers,
                 palette=palette, hue_order=model_order, style_order=model_order,
                 ax=ax_tl, linewidth=2.5, markersize=10)
    ax_tl.set_title('Memorization Accuracy', fontsize=19, fontweight='bold')
    ax_tl.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_tl.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_tl.tick_params(axis='both', labelsize=14)
    ax_tl.get_legend().remove()

    ax_tr = axes_trio[0, 1]
    sns.lineplot(data=df, x='k', y='accuracy_standard_deviation', hue='Label', style='Label', markers=markers,
                 palette=palette, hue_order=model_order, style_order=model_order,
                 ax=ax_tr, linewidth=2.5, markersize=10)
    ax_tr.set_title('Memorization Accuracy Std Dev', fontsize=19, fontweight='bold')
    ax_tr.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_tr.set_ylabel('Std Dev', fontsize=18)
    ax_tr.tick_params(axis='both', labelsize=14)
    ax_tr.get_legend().remove()

    ax_bl = axes_trio[1, 0]
    subset_rel_trio = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    sns.lineplot(data=subset_rel_trio, x='k', y='Relative Diff (%)', hue='Label', style='Label', markers=rel_markers,
                 palette=palette, hue_order=rel_model_order, style_order=rel_model_order,
                 ax=ax_bl, linewidth=2.5, markersize=10)
    ax_bl.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_bl.set_title('Relative Memorization Accuracy vs. Baseline', fontsize=19, fontweight='bold')
    ax_bl.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_bl.set_ylabel('Difference (%)', fontsize=18)
    ax_bl.tick_params(axis='both', labelsize=14)
    ax_bl.get_legend().remove()

    ax_br = axes_trio[1, 1]
    ax_br.axis('off')
    handles_trio, labels_trio = ax_tl.get_legend_handles_labels()
    ax_br.legend(handles_trio, labels_trio, loc='center', fontsize=24,
                 title='Model', title_fontsize=26, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_acc_std_relative.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_acc_std_relative.svg"), format="svg", bbox_inches='tight')

if __name__ == "__main__":
    args = parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.output_dir is None:
        output_dir = determine_output_dir(args.input_file, script_dir)
    else:
        output_dir = args.output_dir
    
    file_path = os.path.join(args.input_dir, args.input_file)
    base_name = os.path.splitext(args.input_file)[0]
    
    print(f"Loading data from: {file_path}")
    print(f"Output directory: {output_dir}")
    
    data_df = load_data(file_path)
    if data_df is not None:
        generate_plots(data_df, output_dir, base_name)
        print(f"Success! All 6 plot categories saved in the '{output_dir}' directory.")