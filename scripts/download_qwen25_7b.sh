#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
model_dir="${1:-${project_root}/models/qwen2/qwen-2.5-instruct-7b}"
model_revision="${MODEL_REVISION:-main}"

mkdir -p "$(dirname "${model_dir}")"
hf download Qwen/Qwen2.5-7B-Instruct \
  --revision "${model_revision}" \
  --local-dir "${model_dir}"

echo "Model downloaded to: ${model_dir}"
echo "Requested revision: ${model_revision}"
