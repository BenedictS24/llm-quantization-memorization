#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

bash main_scripts/run_all_installs.sh
bash main_scripts/run_all_evals.sh
bash main_scripts/run_all_plotting.sh

echo "All tasks complete!"
