from transformers import GPTNeoXForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
import json
import os
from datetime import datetime
from tqdm import tqdm
import numpy as np
import time
import gc
from rich.console import Console
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-K Memorization Evaluation for Pythia models.")
    
    default_models_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
    default_save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "mem_eval_results"))
    default_dataset_cache = os.path.abspath(os.path.join(os.path.dirname(__file__), "pythia-12b_memorized-evals"))
    
    parser.add_argument("--model_base_dir", type=str, default=default_models_path,
                        help="Base directory for models (default: ../models relative to script)")
    parser.add_argument("--model_list", type=str, nargs="+", required=True,
                        help="List of model names to evaluate")
    parser.add_argument("--dataset_id", type=str, default="EleutherAI/pythia-memorized-evals",
                        help="Dataset ID on HuggingFace")
    parser.add_argument("--dataset_split", type=str, default="deduped.12b",
                        help="Dataset split to use (e.g., 'deduped.12b' or 'duped.12b')")
    parser.add_argument("--dataset_cache", type=str, default=default_dataset_cache,
                        help="Cache directory for the dataset")
    parser.add_argument("--context_token_position", type=str, default="end_of_sequence",
                        choices=["start_of_sequence", "end_of_sequence"],
                        help="Where target tokens are located in the sequence")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (e.g., 'cuda:0')")
    parser.add_argument("--eval_token_count", type=int, default=16,
                        help="Number of tokens to generate for evaluation")
    parser.add_argument("--k_step_size", type=int, default=4,
                        help="Step size for context length k")
    parser.add_argument("--start_k", type=int, default=4,
                        help="Starting value of k (context length)")
    parser.add_argument("--end_k", type=int, default=48,
                        help="Ending value of k (context length)")
    parser.add_argument("--number_of_tests", type=int, default=2000,
                        help="Number of samples to evaluate per setting")
    parser.add_argument("--save_results", action="store_true", default=True,
                        help="Whether to save results to file")
    parser.add_argument("--no_save_results", action="store_false", dest="save_results",
                        help="Disable saving results to file")
    parser.add_argument("--save_dir", type=str, default=default_save_dir,
                        help="Directory to save results (default: ../data/mem_eval_results relative to script)")
    parser.add_argument("--test_sequence_length", type=int, default=64,
                        help="Total length of the sample (Context + Target)")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    return parser.parse_args()


def generate_filename(args):
    timestamp = datetime.now().strftime("%d-%b-%Y_%H-%M")
    first_model = args.model_list[0].split('/')[-1]
    model_count = len(args.model_list)
    model_info = f"{first_model}_plus_{model_count-1}_others" if model_count > 1 else first_model
    
    subdir = "deduped" if "deduped" in args.dataset_split else "duped"
    
    filename = (
        f"mem_eval_{model_info}_k{args.start_k}-{args.end_k}_"
        f"{args.context_token_position}_{timestamp}.jsonl"
    )
    return os.path.join(args.save_dir, subdir, filename)


def load_eval_dataset(args):
    dataset = load_dataset(
        args.dataset_id,
        split=args.dataset_split,
        cache_dir=args.dataset_cache
        )
    print(f"Loaded evaluation dataset '{args.dataset_id}' (split: {args.dataset_split}) with {len(dataset)} examples.")
    return dataset


def setup_model_and_tokenizer(model_path, device):
    print(f"Loading model from: {model_path}...")
    
    model = GPTNeoXForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,        
        device_map={"": device},
        cache_dir=f"./{model_path.split('/')[-1]}", 
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        cache_dir=f"./{model_path.split('/')[-1]}",
    )
    
    return model, tokenizer


def evaluate_output(output_tokens, expected_tokens):
    correct = 0
    successive_correct = 0
    mismatch_found = False
    total = len(expected_tokens)
    exact_match = False

    if total == 0:
        return 0.0, False, 0, 0
    
    for out_token, exp_token in zip(output_tokens, expected_tokens):
        if out_token == exp_token:
            correct += 1
            if not mismatch_found:
                successive_correct += 1
        else:
            mismatch_found = True
            
    accuracy = correct / total
    if correct == total:
        exact_match = True
    
    return accuracy, exact_match, successive_correct, correct


def test_memorization(test_sequence, k, model, tokenizer, args):
    if args.context_token_position == "end_of_sequence": 
        separation_index = len(test_sequence) - args.eval_token_count
        prompt_tokens = test_sequence[separation_index-k : separation_index]
        expected_tokens = test_sequence[separation_index:]

    elif args.context_token_position == "start_of_sequence":
        separation_index = k
        prompt_tokens = test_sequence[:separation_index]
        expected_tokens = test_sequence[separation_index:separation_index + args.eval_token_count]

    else:
        raise ValueError("Invalid context_token_position value. Use 'start_of_sequence' or 'end_of_sequence'.")
    
    input_tokens = torch.tensor([prompt_tokens]).to(args.device)
    
    attention_mask = torch.ones_like(input_tokens).to(args.device)

    with torch.no_grad():
        output = model.generate(
            input_ids = input_tokens, 
            attention_mask = attention_mask,
            max_new_tokens = len(expected_tokens),
            do_sample = False, 
            pad_token_id = tokenizer.eos_token_id
        )

    full_output_tokens = output[0].tolist()
    
    output_tokens = full_output_tokens[len(prompt_tokens):]

    return evaluate_output(output_tokens, expected_tokens)


def run_inference_loop(dataset, k, model, tokenizer, args):
    accuracies = []
    successive_counts = []
    correct_counts = []  
    exact_matches = 0

    for sample in tqdm(dataset, leave=False, desc=f"Evaluating k={k}"):
        tokens = sample["tokens"]
        accuracy, exact_match, successive, correct_count = test_memorization(tokens, k, model, tokenizer, args)
        
        accuracies.append(accuracy)
        successive_counts.append(successive)
        correct_counts.append(correct_count)
        
        if exact_match:
            exact_matches += 1
            
    return accuracies, successive_counts, exact_matches, correct_counts


def compile_results(accuracies, successive_counts, exact_matches, correct_counts, runtime, 
                    model_name, k, sample_size, model_footprint_byte, peak_memory_byte, args):
    overall_accuracy = sum(accuracies) / len(accuracies)
    average_successive_correct = sum(successive_counts) / len(successive_counts)
    
    accuracy_standard_deviation = np.std(accuracies)
    successive_correct_standard_deviation = np.std(successive_counts)
    
    average_correct_tokens = overall_accuracy * args.eval_token_count
    timestamp = datetime.now().strftime("%d-%b-%Y_%H-%M-%S")
    exact_match_percentage = exact_matches / sample_size

    token_distribution = np.bincount(correct_counts, minlength=args.eval_token_count + 1).tolist()
    successive_token_distribution = np.bincount(successive_counts, minlength=args.eval_token_count + 1).tolist()

    gpu_details = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_details.append(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        gpu_details.append("No GPU available")

    results = {
        "model_name": model_name,
        "k": k,
        "context_token_position": args.context_token_position,
        "sample_size": sample_size,
        "random_seed": args.random_seed,

        "overall_accuracy": round(overall_accuracy, 4),
        "average_correct_tokens": round(average_correct_tokens, 4),
        "average_successive_correct_tokens": round(average_successive_correct, 4),
        "accuracy_standard_deviation": round(accuracy_standard_deviation, 4),
        "successive_correct_standard_deviation": round(successive_correct_standard_deviation, 4),
        "exact_match_percentage": round(exact_match_percentage, 4),
        "correct_token_distribution": token_distribution,
        "successive_token_distribution": successive_token_distribution,
        "runtime_seconds": round(runtime, 4),
        "model_footprint_byte": int(model_footprint_byte),
        "peak_gpu_memory_byte": int(peak_memory_byte),

        "timestamp": timestamp,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_details": gpu_details
    }
    return results


def save_results_to_json(results, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, "a") as f:
        f.write(json.dumps(results) + "\n")


def print_summary(results):
    console = Console()
    gb = lambda b: b / (1000**3)

    console.print("-" * 40, style="dim")
    console.print(f"[bold cyan]{results['model_name']}[/] (k={results['k']}, n={results['sample_size']})")
    console.print(f"Accuracy:   [bold green]{results['overall_accuracy']:.4f}[/] [dim]±{results['accuracy_standard_deviation']:.3f}[/]")
    console.print(f"Successive: [bold blue]{results['average_successive_correct_tokens']:.4f}[/] [dim]±{results['successive_correct_standard_deviation']:.3f}[/]")
    console.print(f"VRAM Peak:  [bold yellow]{gb(results['peak_gpu_memory_byte']):.2f} GB[/]")
    console.print(f"Runtime:    [bold magenta]{results['runtime_seconds']:.2f}s[/]")
    console.print(f"[dim]Dist: {results['correct_token_distribution']}[/]")
    console.print("-" * 40, style="dim")    


def main(model_name, k, args, dataset_subset, save_filename):
    full_model_path = os.path.join(args.model_base_dir, model_name)

    model, tokenizer = setup_model_and_tokenizer(full_model_path, args.device)
    
    # https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.get_memory_footprint
    model_footprint_byte = model.get_memory_footprint()

    print(f"Starting evaluation for model: {model_name} | k={k}...")
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.empty_cache() 

    start_time = time.time()
    
    accuracies, successive_counts, exact_matches, correct_counts = run_inference_loop(dataset_subset, k, model, tokenizer, args)
    
    runtime = time.time() - start_time

    peak_memory_byte = 0.0
    if torch.cuda.is_available():
        peak_memory_byte = torch.cuda.max_memory_allocated(args.device)

    results = compile_results(
        accuracies, successive_counts, exact_matches, correct_counts,
        runtime, model_name, k, args.number_of_tests,
        model_footprint_byte, peak_memory_byte, args
    )

    if args.save_results:
        save_results_to_json(results, save_filename)
    print_summary(results)

    # https://discuss.pytorch.org/t/cuda-memory-not-released-by-torch-cuda-empty-cache/129913 
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    args = parse_args()
    
    save_filename = generate_filename(args)
    
    dataset = load_eval_dataset(args)
    dataset_subset = dataset.shuffle(seed=args.random_seed).select(range(args.number_of_tests))
    
    if (args.test_sequence_length - args.eval_token_count) % args.k_step_size != 0:
        print("Error: (test_sequence_length - eval_token_count) must be divisible by k_step_size")
        exit(1)
        
    for model_name in args.model_list:
        print(f"\n{'#'*30}")
        print(f"PROCESSING MODEL: {model_name}")
        print(f"{'#'*30}\n")
        
        for k in tqdm(range(args.start_k, args.end_k + 1, args.k_step_size)):
            main(model_name, k, args, dataset_subset, save_filename)