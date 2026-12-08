#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SELECTION_SEEDS=(0 1 2)

run_selection() {
  local rel_dir="$1"
  local output_dir="$2"
  local abs_dir="${ROOT_DIR}/${rel_dir}"
  shift 2

  echo
  echo "============================================================"
  echo "AdaptNC hyperparameter selection: ${rel_dir}"
  echo "Selection seeds: ${SELECTION_SEEDS[*]}"
  echo "============================================================"

  (
    cd "${abs_dir}"
    "${PYTHON:-python}" run_adaptnc_sensitivity.py \
      --output-dir "${output_dir}" \
      --seeds "${SELECTION_SEEDS[@]}" \
      --select-hyperparameters \
      "$@"
  )
}

run_selection \
  "notebooks/case-studies/indoor_localization" \
  "indoor_localization_hyperparameter_selection_results" \
  "$@"
run_selection \
  "notebooks/case-studies/multirotor_experiments" \
  "multirotor_hyperparameter_selection_results" \
  "$@"
run_selection \
  "notebooks/case-studies/social_navigation" \
  "adaptnc_hyperparameter_selection_results" \
  "$@"
