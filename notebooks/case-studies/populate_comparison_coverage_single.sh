#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CASE_STUDIES_DIR="${ROOT_DIR}/notebooks/case-studies"
SEED="${SEED:-42}"

EXPERIMENT_DIRS=(
  "indoor_localization"
  "multirotor_experiments"
  "social_navigation"
)

for experiment_dir in "${EXPERIMENT_DIRS[@]}"; do
  echo
  echo "============================================================"
  echo "Populating comparison_coverage_single: ${experiment_dir}"
  echo "============================================================"

  (
    cd "${CASE_STUDIES_DIR}/${experiment_dir}"
    "${PYTHON:-python}" run_comparison.py --seed "${SEED}" "$@"
  )
done

echo
echo "All single-seed comparison results are ready."
echo "Notebook: ${CASE_STUDIES_DIR}/comparison_coverage_single.ipynb"

if [[ "${OPEN_NOTEBOOK:-0}" == "1" ]]; then
  cd "${CASE_STUDIES_DIR}"
  exec "${PYTHON:-python}" -m jupyter lab comparison_coverage_single.ipynb
fi

echo
echo "To launch it now, rerun with OPEN_NOTEBOOK=1:"
echo "  OPEN_NOTEBOOK=1 $0 $*"
