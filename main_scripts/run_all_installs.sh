#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -z "${VIRTUAL_ENV}" ]]; then
    echo "Warning: No virtual environment detected. Consider activating a venv."
fi

pip install --upgrade pip
pip install -r requirements.txt

python3 test_scripts/test_versions.py
python3 download_scripts/download_pythia-memorized-evals.py
python3 download_scripts/download_and_install_lm-evaluation-harness.py

echo "Setup complete!"
