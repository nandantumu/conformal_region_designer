#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CASE_STUDIES_DIR="${ROOT_DIR}/notebooks/case-studies"
OUTPUT_DIR="${OUTPUT_DIR:-${CASE_STUDIES_DIR}/hyperparameter_selection_plots}"

SUMMARIES=(
  "${CASE_STUDIES_DIR}/indoor_localization/indoor_localization_hyperparameter_selection_results/sensitivity_summary.json"
  "${CASE_STUDIES_DIR}/multirotor_experiments/multirotor_hyperparameter_selection_results/sensitivity_summary.json"
  "${CASE_STUDIES_DIR}/social_navigation/adaptnc_hyperparameter_selection_results/sensitivity_summary.json"
)

AVAILABLE_SUMMARIES=()
for summary in "${SUMMARIES[@]}"; do
  if [[ -f "${summary}" ]]; then
    AVAILABLE_SUMMARIES+=("${summary}")
  else
    echo "Skipping unfinished environment; summary not found:"
    echo "  ${summary}"
  fi
done

if [[ ${#AVAILABLE_SUMMARIES[@]} -eq 0 ]]; then
  echo "No completed sensitivity summaries are available yet." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

"${PYTHON:-python}" "${CASE_STUDIES_DIR}/plot_adaptnc_sensitivity.py" \
  "${AVAILABLE_SUMMARIES[@]}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"

echo
echo "Hyperparameter-selection plots saved in:"
echo "  ${OUTPUT_DIR}"
