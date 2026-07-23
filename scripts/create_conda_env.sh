#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${project_root}"
conda env create --file environment.yml
conda run --name gcsq python -m pip install \
  torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu126

echo "Environment created. Activate it with:"
echo "  conda activate gcsq"
