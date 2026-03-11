import os
import subprocess
import json
import gc
import torch
import time
import argparse
import shutil
from datetime import datetime
from rich.console import Console
from rich.table import Table
# https://github.com/EleutherAI/lm-evaluation-harness
# https://huggingface.co/docs/leaderboards/en/open_llm_leaderboard/archive
# https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/README.md

def parse_args():
    parser = argparse.ArgumentParser(description="Run LM evaluation for configured models and tasks.")

    default_model_base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
    default_results_base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "perf_eval_results"))

    parser.add_argument("--model_base_dir", type=str, default=default_model_base_dir,
                        help="Base directory for models (default: ../models)")
    parser.add_argument("--results_base_dir", type=str, default=default_results_base_dir,
                        help="Directory to store evaluation results (default: ../data/perf_eval_results)")
    parser.add_argument("--model_list", type=str, nargs="+", required=True,
                        help="List of model names to evaluate")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (e.g., 'cuda:0')")
    parser.add_argument("--tasks", type=str, nargs="+",
                        default=["arc_challenge", "hellaswag", "mmlu", "truthfulqa_mc2", "winogrande", "gsm8k"],
                        help="Tasks to run from lm-eval-harness")
    parser.add_argument("--shots", type=int, nargs="+", default=None,
                        help="Few-shot counts matching the tasks list (one value or one per task). If not specified, uses task defaults.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for evaluation (default: 42)")
    return parser.parse_args()


def build_tasks_config(task_names, shot_values):
    if shot_values is None:
        return {name: None for name in task_names}
    
    if len(shot_values) == 1:
        single_shot = shot_values[0]
        return {name: single_shot for name in task_names}

    if len(task_names) != len(shot_values):
        raise ValueError("Length of --tasks and --shots must match unless a single --shots value is provided")

    tasks_config = {}
    for name, shot in zip(task_names, shot_values):
        tasks_config[name] = shot
    return tasks_config


console = Console()

def move_results_from_nested_dir(model_output_dir):
    subdirs = []
    for item in os.listdir(model_output_dir):
        item_path = os.path.join(model_output_dir, item)
        if os.path.isdir(item_path):
            subdirs.append(item)
    
    if len(subdirs) == 1:
        nested_dir = os.path.join(model_output_dir, subdirs[0])
        console.print(f"  [yellow]Moving results from nested directory: {subdirs[0]}[/]")
        
        for item in os.listdir(nested_dir):
            src = os.path.join(nested_dir, item)
            dst = os.path.join(model_output_dir, item)
            shutil.move(src, dst)
        
        os.rmdir(nested_dir)
        console.print(f"  [green]✓[/] Results moved to {model_output_dir}")

def run_evaluation(args):
    tasks_config = build_tasks_config(args.tasks, args.shots)

    for model_name in args.model_list:
        full_model_path = os.path.join(args.model_base_dir, model_name)
        
        if not os.path.exists(full_model_path):
            console.print(f"[bold red][SKIP][/] Path not found: {full_model_path}")
            continue
        # The automatic batch size selection does not work well for 8-bit models
        # so I set it manually here - if you still have problems, lower it further
        batch_size = "7" if "-8bit" in model_name else "auto"
        subdir = "deduped" if "deduped" in model_name else "duped"
        
        timestamp = datetime.now().strftime("%d-%b-%Y_%H-%M")
        model_output_dir = os.path.join(args.results_base_dir, subdir, f"{model_name}_{timestamp}")
        os.makedirs(model_output_dir, exist_ok=True)

        console.print(f"\n[bold green]>>> EVALUATING: {model_name}[/]")
        for task_name, shots in tasks_config.items():
            shots_display = shots if shots is not None else "default"
            console.print(f"  [cyan]Task:[/] {task_name:<15} | [cyan]Shots:[/] {shots_display}")
            
            cmd = [
                "lm_eval",
                "--model", "hf",
                "--model_args", f"pretrained={full_model_path},trust_remote_code=true",
                "--tasks", task_name,
                "--device", args.device,
                "--batch_size", str(batch_size),
                "--output_path", model_output_dir,
                "--seed", str(args.seed)
            ]
            
            if shots is not None:
                cmd.extend(["--num_fewshot", str(shots)])

            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError:
                console.print(f"    [bold red]✗[/] Failed {task_name}")

        move_results_from_nested_dir(model_output_dir)

        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args)