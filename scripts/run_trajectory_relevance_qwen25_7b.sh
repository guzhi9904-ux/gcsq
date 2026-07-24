#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
active_env="${CONDA_DEFAULT_ENV:-}"

if [[ "$(basename "${active_env}")" != "gcsq" ]]; then
  echo "Expected the Conda environment 'gcsq' to be active."
  echo "Run: conda activate gcsq"
  exit 2
fi

cd "${project_root}"
python scripts/preflight.py --config configs/trajectory_relevance_qwen25_7b.yaml
python -m unittest discover -s tests -v
python src/run_trajectory_relevance.py --config configs/trajectory_relevance_qwen25_7b.yaml
