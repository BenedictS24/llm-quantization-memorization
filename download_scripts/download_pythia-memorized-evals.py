import os
import argparse
from datasets import load_dataset

# https://huggingface.co/datasets/EleutherAI/pythia-memorized-evals/viewer/default/duped.12b.123000?views[]=duped12b123000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download EleutherAI pythia-memorized-evals dataset."
    )

    default_cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "test_memorization", "pythia-12b_memorized-evals"))
    
    parser.add_argument("--dataset_id", type=str, default="EleutherAI/pythia-memorized-evals",
                        help="Dataset ID on HuggingFace")
    parser.add_argument("--cache_dir", type=str, default=default_cache_dir,
                        help="Cache directory for the dataset")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    os.makedirs(args.cache_dir, exist_ok=True)
    
    print(f"--- Loading Dataset ---")
    print(f"Dataset: {args.dataset_id}")
    
    try:
        dataset = load_dataset(
            args.dataset_id,
            cache_dir=args.cache_dir
        )
    
        print("\nSuccess! Dataset loaded.")
        print(dataset)
    
    except Exception as e:
        print(f"\nError loading dataset: {e}")


if __name__ == "__main__":
    main()