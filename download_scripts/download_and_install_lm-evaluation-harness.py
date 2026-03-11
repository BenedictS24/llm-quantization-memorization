import os
import sys
import subprocess
import argparse

"""
Version used:
    commit 5d7dc4c0bbaac6f1186a8086bbb9c1da43be24cf (HEAD -> main)
    Author: bobchenyx <chen.yixia@northeastern.edu>
    Date:   Tue Dec 23 10:44:35 2025 -0500

    Update code_x_glue link in README.md (#3476)
"""

def parse_args():
    parser = argparse.ArgumentParser(
        description="Clone and install lm-evaluation-harness into a target directory."
    )

    default_target_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "test_performance"))
    
    parser.add_argument("--target_dir", type=str, default=default_target_dir,
                        help="Directory where lm-evaluation-harness will be cloned and installed")
    parser.add_argument("--repo_url", type=str, default="https://github.com/EleutherAI/lm-evaluation-harness.git",
                        help="Git repository URL")
    parser.add_argument("--repo_name", type=str, default="lm-evaluation-harness",
                        help="Name of the cloned repository directory")
    
    return parser.parse_args()

def run_command(command, description):
    print(f"\n--- {description} ---")
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error occurred while: {description}")
        sys.exit(1)

def main():
    args = parse_args()

    print(f"Target Directory: {args.target_dir}")
    os.makedirs(args.target_dir, exist_ok=True)
    os.chdir(args.target_dir)

    if os.path.isdir(args.repo_name):
        print(f"'{args.repo_name}' already exists. Pulling latest changes...")
        os.chdir(args.repo_name)
        run_command(["git", "pull"], "Git Pull")
    else:
        print(f"Cloning {args.repo_name}...")
        run_command(["git", "clone", args.repo_url], "Git Clone")
        os.chdir(args.repo_name)

    run_command(
        [sys.executable, "-m", "pip", "install", "-e", "."], 
        "Step 1: Installing core evaluation framework"
    )

    run_command(
        [sys.executable, "-m", "pip", "install", ".[hf]"], 
        "Step 2: Installing Hugging Face backend"
    )

    run_command(
        [sys.executable, "-m", "pip", "install", ".[vllm]"], 
        "Step 3: Installing vLLM backend"
    )

    run_command(
        [sys.executable, "-m", "pip", "install", "bitsandbytes", "accelerate", "scipy"], 
        "Step 4: Installing quantization libraries"
    )

    print("Installation complete!")
    print(f"Installed in: {os.getcwd()}")

if __name__ == "__main__":
    main()
