#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
K_SEEDS="${K_SEEDS:-5}"

EXPERIMENT_DIRS=(
  "notebooks/case-studies/indoor_localization"
  "notebooks/case-studies/multirotor_experiments"
  "notebooks/case-studies/social_navigation"
)

run_experiment() {
  local rel_dir="$1"
  local abs_dir="${ROOT_DIR}/${rel_dir}"
  shift

  echo
  echo "============================================================"
  echo "Running AdaptNC sensitivity: ${rel_dir}"
  echo "============================================================"

  cd "${abs_dir}"
  "${PYTHON:-python}" run_adaptnc_sensitivity.py --k-seeds "${K_SEEDS}" "$@"
}

for rel_dir in "${EXPERIMENT_DIRS[@]}"; do
  run_experiment "${rel_dir}" "$@"
done
