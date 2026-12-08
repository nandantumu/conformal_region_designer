#!/usr/bin/env bash
set -euo pipefail

trap 'echo; echo "Interrupted; stopping the comparison pipeline."; exit 130' INT

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOBS="${COMPARISON_JOBS:-4}"
FORWARD_ARGS=()

while (($#)); do
  case "$1" in
    --jobs)
      if (($# < 2)); then
        echo "error: --jobs requires a positive integer" >&2
        exit 2
      fi
      JOBS="$2"
      shift 2
      ;;
    --jobs=*)
      JOBS="${1#*=}"
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: --jobs must be a positive integer (received: ${JOBS})" >&2
  exit 2
fi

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
  echo "Running ${rel_dir}"
  echo "============================================================"

  cd "${abs_dir}"
  "${PYTHON:-python}" run_comparison_seeds.py \
    --k-seeds 50 \
    --jobs "${JOBS}" \
    "${FORWARD_ARGS[@]}"
}

echo "Running comparison seeds with up to ${JOBS} parallel jobs."

for rel_dir in "${EXPERIMENT_DIRS[@]}"; do
  run_experiment "${rel_dir}"
done
