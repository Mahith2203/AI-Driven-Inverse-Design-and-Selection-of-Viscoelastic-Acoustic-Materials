#!/usr/bin/env bash
# Run the whole pipeline. Usage: ./run_all.sh [configs/default.yaml|configs/quick.yaml]
set -euo pipefail
CFG="${1:-configs/default.yaml}"
cd "$(dirname "$0")"
for s in 01_validate_porous_textile 02_build_library 03_generate_dataset 04_train_models 05_evaluate_inverse 06_design_and_select 07_make_report; do
  echo -e "\n================ $s ================"
  python scripts/$s.py --config "$CFG"
done
