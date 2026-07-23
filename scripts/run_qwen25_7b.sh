#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

cd "${project_root}"
"${python_bin}" scripts/preflight.py
"${python_bin}" -m unittest discover -s tests -v
"${python_bin}" src/run_subspace_probe.py --config configs/pilot_qwen25_7b_instruct.yaml
