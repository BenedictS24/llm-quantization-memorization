import os
import argparse

# https://huggingface.co/EleutherAI/pythia-12b


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a specific revision of EleutherAI Pythia-12B to a target directory."
    )

    default_model_id = "EleutherAI/pythia-12b"
    default_training_step = "step143000"
    default_base_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

    parser.add_argument("--model_id", type=str, default=default_model_id,
                        help="Hugging Face repo id (e.g., 'EleutherAI/pythia-12b' or 'EleutherAI/pythia-12b-deduped')")
    parser.add_argument("--training_step", type=str, default=default_training_step,
                        help="Model revision to download (e.g., 'step143000')")
    parser.add_argument("--base_folder", type=str, default=default_base_folder,
                        help="Base folder where the model will be stored (default: ../models)")

    return parser.parse_args()

def main():
    args = parse_args()
    repo_name = args.model_id.split("/")[-1]
    
    if repo_name == "pythia-12b":
        save_path = os.path.join(args.base_folder, f"{repo_name}-duped-{args.training_step}")
    else:
        save_path = os.path.join(args.base_folder, f"{repo_name}-{args.training_step}")
    
    os.makedirs(save_path, exist_ok=True)

    print("--- Starting Download ---")
    print(f"Model: {args.model_id}")
    print(f"Training Step: {args.training_step}")
    print(f"Target Directory: {save_path}")

    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            repo_id=args.model_id,
            revision=args.training_step,
            local_dir=save_path,
        )
        print(f"\nSuccess! Model saved to: {path}")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()
