import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.colors as mcolors
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Generate comparison plots from two memorization evaluation results (start vs end of sequence).")
    
    default_input_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "mem_eval_results"))
    
    parser.add_argument("--input_dir", type=str, default=default_input_dir,
                        help="Directory containing input JSONL files (default: ../../data/mem_eval_results relative to script)")
    parser.add_argument("--file_end", type=str, required=True,
                        help="Name of the JSONL file for end of sequence evaluation")
    parser.add_argument("--file_start", type=str, required=True,
                        help="Name of the JSONL file for start of sequence evaluation")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save output plots (default: auto-determined based on input filename)")
    parser.add_argument("--base_name", type=str, default="mem_eval_comparison_start_vs_end",
                        help="Base name for output plot files (default: mem_eval_comparison_start_vs_end)")
    
    return parser.parse_args()

def determine_output_dir(input_file, script_dir):

    if 'deduped' in input_file.lower():
        subdir = 'deduped'
    elif 'duped' in input_file.lower():
        subdir = 'duped'
    else:
        subdir = 'duped'
    
    return os.path.abspath(os.path.join(script_dir, "..", "mem_eval", subdir))

def lighten_color(color, amount=0.4):
    try:
        c = mcolors.to_rgb(color)
        return tuple((1 - amount) * val + amount for val in c)
    except:
        return color

def clean_model_name(name):
    if "nf4bit" in name: return "NF4 (4-bit Normal Float)"
    elif "fp4bit" in name: return "FP4 (4-bit Float)"
    elif "8bit" in name: return "Int8 (8-bit)"
    else: return "FP16 (Baseline)"

def load_data(input_dir, filename, position_label):
    full_path = os.path.join(input_dir, filename)
    if not os.path.exists(full_path):
        print(f"Error: File not found at {full_path}")
        return None
    
    data = []
    with open(full_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    df['Label'] = df['model_name'].apply(clean_model_name)
    df['Position'] = position_label
    df['Combined_Label'] = df['Label'] + " (" + position_label + ")"
    
    if 'model_footprint_byte' in df.columns:
        df['model_footprint_gb'] = df['model_footprint_byte'] / (1024**3)
    if 'peak_gpu_memory_byte' in df.columns:
        df['peak_gpu_memory_gb'] = df['peak_gpu_memory_byte'] / (1024**3)
        
    return df

def generate_plots(df, output_dir, base_name):
    os.makedirs(output_dir, exist_ok=True)
    svg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "svg"))
    os.makedirs(svg_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    model_order = ["FP16 (Baseline)", "Int8 (8-bit)", "NF4 (4-bit Normal Float)", "FP4 (4-bit Float)"]
    base_palette = {
        "FP16 (Baseline)": "#ffb000", 
        "Int8 (8-bit)": "#fe6100", 
        "NF4 (4-bit Normal Float)": "#dc267f", 
        "FP4 (4-bit Float)": "#785ef0"
    }
    base_markers = {
        "FP16 (Baseline)": "o",
        "Int8 (8-bit)": "s",
        "NF4 (4-bit Normal Float)": "^",
        "FP4 (4-bit Float)": "D"
    }

    full_palette = {}
    full_markers = {}
    start_order = []
    end_order = []
    for model in model_order:
        end_label = f"{model} (End of Sequence)"
        start_label = f"{model} (Start of Sequence)"
        
        full_palette[start_label] = base_palette[model]
        full_palette[end_label] = lighten_color(base_palette[model], amount=0.6)
        full_markers[end_label] = base_markers[model]
        full_markers[start_label] = base_markers[model]
        
        start_order.append(start_label)
        end_order.append(end_label)

    hue_order = end_order + start_order

    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    axes_flat = axes1.flatten()
    metrics = [
        ('overall_accuracy', 'Memorization Accuracy (0.0 - 1.0)'),
        ('exact_match_percentage', 'Verbatim Memorization % (0.0 - 1.0)'),
        ('average_successive_correct_tokens', 'Avg Successive Correct Tokens'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]
    
    for i, (col, title) in enumerate(metrics):
        ax = axes_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Combined_Label', style='Combined_Label', markers=full_markers,
                     palette=full_palette, hue_order=hue_order, style_order=hue_order, ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=19, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.set_ylabel(title, fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()
        
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(os.path.join(output_dir, f"{base_name}_performance.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_performance.svg"), bbox_inches='tight', format="svg")

    fig2, axes2 = plt.subplots(3, 1, figsize=(12, 18))

    sns.lineplot(data=df, x='k', y='runtime_seconds', hue='Combined_Label', style='Combined_Label', markers=full_markers,
                 palette=full_palette, hue_order=hue_order, style_order=hue_order, ax=axes2[0], linewidth=2.5)
    axes2[0].set_title('Runtime (Seconds) per Prefix Length (k)', fontsize=18, fontweight='bold')
    axes2[0].set_xlabel('Prefix Length (k)', fontsize=14)
    axes2[0].set_ylabel('Runtime (Seconds)', fontsize=14)
    axes2[0].tick_params(axis='both', labelsize=12)
    axes2[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11, title_fontsize=12)

    unique_df = df.drop_duplicates(['Label', 'Position']).copy()
    unique_df['Label'] = pd.Categorical(unique_df['Label'], categories=model_order, ordered=True)
    melted_vram = unique_df.melt(id_vars=['Label', 'Position'], value_vars=['model_footprint_gb', 'peak_gpu_memory_gb'], 
                                 var_name='Metric', value_name='GB')
    melted_vram['Metric_Pos'] = melted_vram['Metric'] + " (" + melted_vram['Position'] + ")"
    sns.barplot(data=melted_vram, x='Label', y='GB', hue='Metric_Pos', ax=axes2[1], palette="Paired")
    axes2[1].set_title('VRAM Comparison: Static Footprint vs. Peak Memory', fontsize=18, fontweight='bold')
    axes2[1].set_ylabel('GB', fontsize=14)
    axes2[1].tick_params(axis='both', labelsize=12)
    axes2[1].legend(title='Metric & Sequence Position', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11, title_fontsize=12)
    for container in axes2[1].containers:
        axes2[1].bar_label(container, fmt='%.2f GB', padding=3, fontsize=12)

    avg_runtime = df.groupby(['Label', 'Position', 'Combined_Label'])['runtime_seconds'].mean().reset_index()
    avg_runtime['Label'] = pd.Categorical(avg_runtime['Label'], categories=model_order, ordered=True)
    sns.barplot(data=avg_runtime, x='Label', y='runtime_seconds', hue='Combined_Label', palette=full_palette, ax=axes2[2])
    axes2[2].set_title('Average Runtime per Model (Across all k)', fontsize=18, fontweight='bold')
    axes2[2].set_ylabel('Runtime (Seconds)', fontsize=14)
    axes2[2].tick_params(axis='both', labelsize=12)
    axes2[2].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11, title_fontsize=12)
    for container in axes2[2].containers:
        axes2[2].bar_label(container, fmt='%.1f s', padding=3, fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_efficiency.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_efficiency.svg"), bbox_inches='tight', format="svg")

    fig3, ax3 = plt.subplots(1, 1, figsize=(12, 6))
    sns.lineplot(data=df, x='k', y='successive_correct_standard_deviation',
                 hue='Combined_Label', style='Combined_Label', markers=full_markers,
                 palette=full_palette, hue_order=hue_order, style_order=hue_order,
                 ax=ax3, linewidth=2.5, markersize=10)
    ax3.set_title('Successive Tokens Std Deviation', fontsize=19, fontweight='bold')
    ax3.set_xlabel('Prefix Length (k)', fontsize=20)
    ax3.set_ylabel('Successive Tokens Std Deviation', fontsize=20)
    ax3.tick_params(axis='both', labelsize=16)
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=16, title_fontsize=18)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_variability.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_variability.svg"), bbox_inches='tight', format="svg")

    metrics_to_compare = [
        ('overall_accuracy', 'Relative Memorization Accuracy'), 
        ('exact_match_percentage', 'Relative Verbatim Memorization %'),
        ('average_successive_correct_tokens', 'Relative Avg Successive Tokens'),
        ('accuracy_standard_deviation', 'Relative Mem. Accuracy Std Dev')
    ]
    
    relative_data = []
    for pos in df['Position'].unique():
        pos_df = df[df['Position'] == pos]
        baseline_df = pos_df[pos_df['Label'] == "FP16 (Baseline)"].set_index('k')
        
        for label in model_order:
            if label == "FP16 (Baseline)": continue
            
            model_subset = pos_df[pos_df['Label'] == label].set_index('k')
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
                            'Position': pos,
                            'Combined_Label': f"{label} ({pos})",
                            'Metric': name,
                            'Relative Diff (%)': rel_diff
                        })

    rel_df = pd.DataFrame(relative_data)
    fig4, axes4 = plt.subplots(2, 2, figsize=(16, 12))
    axes4_flat = axes4.flatten()
    
    rel_hue_order = [h for h in hue_order if "FP16" not in h]

    for i, (col, name) in enumerate(metrics_to_compare):
        ax = axes4_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        rel_style_order = [h for h in hue_order if "FP16" not in h]
        rel_markers = {k: v for k, v in full_markers.items() if "FP16" not in k}
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Combined_Label', style='Combined_Label', markers=rel_markers,
                     palette=full_palette, hue_order=rel_hue_order, style_order=rel_style_order, ax=ax, linewidth=2.5, markersize=10)
        
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(f'{name} vs. Baseline', fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

    handles, labels = axes4_flat[0].get_legend_handles_labels()
    fig4.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)

    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_diff.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_diff.svg"), bbox_inches='tight', format="svg")

    fig5, axes5 = plt.subplots(1, 2, figsize=(13, 7))
    axes5_flat = axes5.flatten()

    metrics_acc_std = [
        ('overall_accuracy', 'Memorization Accuracy (0.0 - 1.0)'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]

    for i, (col, title) in enumerate(metrics_acc_std):
        ax = axes5_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Combined_Label', style='Combined_Label', markers=full_markers,
                     palette=full_palette, hue_order=hue_order, style_order=hue_order, ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=24, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.set_ylabel(title, fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

    handles, labels = axes5_flat[0].get_legend_handles_labels()
    fig5.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34)

    plt.savefig(os.path.join(output_dir, f"{base_name}_acc_std.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_acc_std.svg"), bbox_inches='tight', format="svg")

    fig6, axes6 = plt.subplots(1, 2, figsize=(13, 7))
    axes6_flat = axes6.flatten()

    metrics_verb_std = [
        ('exact_match_percentage', 'Verbatim Memorization % (0.0 - 1.0)'),
        ('accuracy_standard_deviation', 'Memorization Accuracy Std Dev')
    ]

    for i, (col, title) in enumerate(metrics_verb_std):
        ax = axes6_flat[i]
        sns.lineplot(data=df, x='k', y=col, hue='Combined_Label', style='Combined_Label', markers=full_markers,
                     palette=full_palette, hue_order=hue_order, style_order=hue_order, ax=ax, linewidth=2.5, markersize=10)
        ax.set_title(title, fontsize=24, fontweight='bold')
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.set_ylabel(title, fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

    handles, labels = axes6_flat[0].get_legend_handles_labels()
    fig6.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34)

    plt.savefig(os.path.join(output_dir, f"{base_name}_verbatim_std.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_verbatim_std.svg"), bbox_inches='tight', format="svg")

    fig7, axes7 = plt.subplots(1, 2, figsize=(13, 7))
    axes7_flat = axes7.flatten()

    metrics_rel_acc_std = [
        ('Relative Memorization Accuracy', 'Relative Memorization Accuracy vs. Baseline'),
        ('Relative Mem. Accuracy Std Dev', 'Relative Mem. Accuracy Std Dev vs. Baseline')
    ]

    for i, (name, plot_title) in enumerate(metrics_rel_acc_std):
        ax = axes7_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        rel_style_order = [h for h in hue_order if "FP16" not in h]
        rel_markers_local = {k: v for k, v in full_markers.items() if "FP16" not in k}
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Combined_Label', style='Combined_Label',
                     markers=rel_markers_local, palette=full_palette, hue_order=rel_hue_order,
                     style_order=rel_style_order, ax=ax, linewidth=2.5, markersize=10)
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(plot_title, fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

        for combined_label in subset['Combined_Label'].unique():
            label_subset = subset[subset['Combined_Label'] == combined_label]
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
                        ha=ha, va='bottom', color=full_palette.get(combined_label, 'black'))

    handles, labels = axes7_flat[0].get_legend_handles_labels()
    fig7.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34)
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_acc_std.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_acc_std.svg"), bbox_inches='tight', format="svg")

    fig8, axes8 = plt.subplots(1, 2, figsize=(13, 7))
    axes8_flat = axes8.flatten()

    metrics_rel_verb_std = [
        ('Relative Verbatim Memorization %', 'Relative Verbatim Memorization % vs. Baseline'),
        ('Relative Mem. Accuracy Std Dev', 'Relative Mem. Accuracy Std Dev vs. Baseline')
    ]

    for i, (name, plot_title) in enumerate(metrics_rel_verb_std):
        ax = axes8_flat[i]
        subset = rel_df[rel_df['Metric'] == name]
        rel_style_order = [h for h in hue_order if "FP16" not in h]
        rel_markers_local = {k: v for k, v in full_markers.items() if "FP16" not in k}
        sns.lineplot(data=subset, x='k', y='Relative Diff (%)', hue='Combined_Label', style='Combined_Label',
                     markers=rel_markers_local, palette=full_palette, hue_order=rel_hue_order,
                     style_order=rel_style_order, ax=ax, linewidth=2.5, markersize=10)
        ax.axhline(0, color='black', linestyle='--', alpha=0.6)
        ax.set_title(plot_title, fontsize=19, fontweight='bold')
        ax.set_ylabel('Difference (%)', fontsize=20)
        ax.set_xlabel('Prefix Length (k)', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.get_legend().remove()

        for combined_label in subset['Combined_Label'].unique():
            label_subset = subset[subset['Combined_Label'] == combined_label]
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
                        ha=ha, va='bottom', color=full_palette.get(combined_label, 'black'))

    handles, labels = axes8_flat[0].get_legend_handles_labels()
    fig8.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                ncol=2, fontsize=16, title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34)
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_verbatim_std.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_verbatim_std.svg"), bbox_inches='tight', format="svg")

    fig_acc_only, ax_acc_only = plt.subplots(figsize=(12, 7))
    for label in hue_order:
        subset = df[df['Combined_Label'] == label].sort_values('k')
        ax_acc_only.plot(
            subset['k'],
            subset['overall_accuracy'],
            marker=full_markers[label],
            color=full_palette[label],
            linewidth=2.5,
            markersize=7,
            label=label
        )
    ax_acc_only.set_title('Memorization Accuracy (Merged)', fontsize=22, fontweight='bold')
    ax_acc_only.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_acc_only.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_acc_only.tick_params(axis='both', labelsize=14)
    ax_acc_only.legend(fontsize=16, title='Model & Position', title_fontsize=18, ncol=2)
    ax_acc_only.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_only.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_only.svg"), format="svg", bbox_inches='tight')

    fig_rel_acc, ax_rel_acc = plt.subplots(figsize=(12, 7))
    subset_rel_acc = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    rel_style_order_local = [h for h in hue_order if 'FP16' not in h]
    rel_markers_local = {k: v for k, v in full_markers.items() if 'FP16' not in k}
    for label in rel_style_order_local:
        ls = subset_rel_acc[subset_rel_acc['Combined_Label'] == label].sort_values('k')
        ax_rel_acc.plot(
            ls['k'], ls['Relative Diff (%)'],
            marker=rel_markers_local[label],
            color=full_palette[label],
            linewidth=2.5,
            markersize=7,
            label=label
        )
    ax_rel_acc.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_rel_acc.set_title('Relative Memorization Accuracy vs. Baseline (Merged)', fontsize=19, fontweight='bold')
    ax_rel_acc.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_rel_acc.set_ylabel('Difference (%)', fontsize=18)
    ax_rel_acc.tick_params(axis='both', labelsize=14)
    ax_rel_acc.legend(fontsize=16, title='Model & Position', title_fontsize=18, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_relative_accuracy_only.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_relative_accuracy_only.svg"), format="svg", bbox_inches='tight')

    fig_acc, ax_acc = plt.subplots(figsize=(12, 7))
    for label in hue_order:
        subset = df[df['Combined_Label'] == label].sort_values('k')
        ax_acc.fill_between(
            subset['k'],
            subset['overall_accuracy'] - subset['accuracy_standard_deviation'],
            subset['overall_accuracy'] + subset['accuracy_standard_deviation'],
            color=full_palette[label],
            alpha=0.15
        )
        ax_acc.plot(
            subset['k'],
            subset['overall_accuracy'],
            marker=full_markers[label],
            color=full_palette[label],
            linewidth=2.5,
            markersize=7,
            label=label
        )
    ax_acc.set_title('Memorization Accuracy with Std Dev (Merged)', fontsize=22, fontweight='bold')
    ax_acc.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_acc.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_acc.tick_params(axis='both', labelsize=14)
    ax_acc.legend(fontsize=16, title='Model & Position', title_fontsize=18, ncol=2)
    ax_acc.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_confbar.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_confbar.svg"), format="svg", bbox_inches='tight')

    fig_comb, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 7))

    for label in hue_order:
        subset = df[df['Combined_Label'] == label].sort_values('k')
        ax_l.plot(
            subset['k'], subset['overall_accuracy'],
            marker=full_markers[label], color=full_palette[label],
            linewidth=2.5, markersize=7, label=label
        )
    ax_l.set_title('Memorization Accuracy (Merged)', fontsize=22, fontweight='bold')
    ax_l.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_l.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_l.tick_params(axis='both', labelsize=14)
    ax_l.set_ylim(bottom=0)

    rel_style_order_comb = [h for h in hue_order if 'FP16' not in h]
    rel_markers_comb = {k: v for k, v in full_markers.items() if 'FP16' not in k}
    subset_rel_comb = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    for label in rel_style_order_comb:
        ls = subset_rel_comb[subset_rel_comb['Combined_Label'] == label].sort_values('k')
        ax_r.plot(
            ls['k'], ls['Relative Diff (%)'],
            marker=rel_markers_comb[label], color=full_palette[label],
            linewidth=2.5, markersize=7, label=label
        )
    ax_r.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_r.set_title('Relative Memorization Accuracy vs. Baseline', fontsize=19, fontweight='bold')
    ax_r.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_r.set_ylabel('Difference (%)', fontsize=18)
    ax_r.tick_params(axis='both', labelsize=14)

    handles, labels = ax_l.get_legend_handles_labels()
    fig_comb.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                    ncol=2, fontsize=16, title='Model & Position', title_fontsize=18, frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34)
    plt.savefig(os.path.join(output_dir, f"{base_name}_accuracy_and_relative.pdf"), format="pdf", bbox_inches='tight')
    plt.savefig(os.path.join(svg_dir, f"{base_name}_accuracy_and_relative.svg"), format="svg", bbox_inches='tight')

    fig_trio, axes_trio = plt.subplots(2, 2, figsize=(16, 10))

    ax_tl = axes_trio[0, 0]
    sns.lineplot(data=df, x='k', y='overall_accuracy', hue='Combined_Label', style='Combined_Label',
                 markers=full_markers, palette=full_palette, hue_order=hue_order, style_order=hue_order,
                 ax=ax_tl, linewidth=2.5, markersize=10)
    ax_tl.set_title('Memorization Accuracy', fontsize=19, fontweight='bold')
    ax_tl.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_tl.set_ylabel('Memorization Accuracy', fontsize=18)
    ax_tl.tick_params(axis='both', labelsize=14)
    ax_tl.get_legend().remove()

    ax_tr = axes_trio[0, 1]
    sns.lineplot(data=df, x='k', y='accuracy_standard_deviation', hue='Combined_Label', style='Combined_Label',
                 markers=full_markers, palette=full_palette, hue_order=hue_order, style_order=hue_order,
                 ax=ax_tr, linewidth=2.5, markersize=10)
    ax_tr.set_title('Memorization Accuracy Std Dev', fontsize=19, fontweight='bold')
    ax_tr.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_tr.set_ylabel('Std Dev', fontsize=18)
    ax_tr.tick_params(axis='both', labelsize=14)
    ax_tr.get_legend().remove()

    ax_bl = axes_trio[1, 0]
    subset_rel_trio = rel_df[rel_df['Metric'] == 'Relative Memorization Accuracy']
    rel_hue_order_trio = [h for h in hue_order if 'FP16' not in h]
    rel_markers_trio = {k: v for k, v in full_markers.items() if 'FP16' not in k}
    sns.lineplot(data=subset_rel_trio, x='k', y='Relative Diff (%)', hue='Combined_Label', style='Combined_Label',
                 markers=rel_markers_trio, palette=full_palette, hue_order=rel_hue_order_trio,
                 style_order=rel_hue_order_trio, ax=ax_bl, linewidth=2.5, markersize=10)
    ax_bl.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax_bl.set_title('Relative Memorization Accuracy vs. Baseline', fontsize=19, fontweight='bold')
    ax_bl.set_xlabel('Prefix Length (k)', fontsize=18)
    ax_bl.set_ylabel('Difference (%)', fontsize=18)
    ax_bl.tick_params(axis='both', labelsize=14)
    ax_bl.get_legend().remove()

    ax_br = axes_trio[1, 1]
    ax_br.axis('off')
    handles_trio, labels_trio = ax_tl.get_legend_handles_labels()
    ax_br.legend(handles_trio, labels_trio, loc='center', fontsize=21,
                 title='Model & Position', title_fontsize=23, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_acc_std_relative.pdf"), bbox_inches='tight', format="pdf")
    plt.savefig(os.path.join(svg_dir, f"{base_name}_acc_std_relative.svg"), bbox_inches='tight', format="svg")

if __name__ == "__main__":
    args = parse_args()
    
    if args.output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = determine_output_dir(args.file_end, script_dir)
    else:
        output_dir = args.output_dir
    
    df_end = load_data(args.input_dir, args.file_end, "End of Sequence")
    df_start = load_data(args.input_dir, args.file_start, "Start of Sequence")
    
    if df_end is not None and df_start is not None:
        combined_df = pd.concat([df_end, df_start], ignore_index=True)
        generate_plots(combined_df, output_dir, args.base_name)
        print(f"Comprehensive comparison plots (including relative differences) saved in the '{output_dir}' directory.")