# GCSQ Experiments

Reproducible GO/NO-GO experiments for Generation-Critical Subspace
Quantization.

The current code is a **pre-quantization diagnostic**, not an RTN/GPTQ/AWQ
implementation. It measures whether a stable generation-sensitive hidden
subspace exists before investing in real W4 error shaping.

## Current evidence

The globally fixed-projector hypothesis is a smoke-level NO-GO on OPT-125M
and OPT-1.3B. The Qwen2.5-7B-Instruct pilot is prepared to determine whether
that result persists at the target scale.

- `EXPERIMENT_PLAN.md`: pre-registered hypotheses and gates.
- `INITIAL_FINDINGS.md`: existing small-model findings.
- `SERVER_GUIDE.md`: Linux server setup and Qwen2.5-7B run instructions.
- `configs/pilot_qwen25_7b_instruct.yaml`: target pilot configuration.
- `src/run_subspace_probe.py`: subspace spectroscopy runner.
- `tests/test_probe_math.py`: mathematical and implementation checks.

## Quick start on a Linux server

```bash
bash scripts/create_conda_env.sh
conda activate gcsq
bash scripts/download_qwen25_7b.sh
python scripts/prepare_wikitext.py
bash scripts/run_qwen25_7b.sh
```

The server profile is Python 3.11, PyTorch 2.8.0, and CUDA 12.6. The lightweight
`environment.yml` creates the Python environment and project dependencies; the
setup script then installs the matching official `cu126` PyTorch wheel.

The default layout expects:

```text
models/qwen2/qwen-2.5-instruct-7b/
data/wikitext2_train.txt
```

Model files, calibration data, logs, and raw result directories are excluded
from Git. See `SERVER_GUIDE.md` for hardware requirements and detailed steps.

## What the pilot computes

1. final normalized hidden states;
2. LM-head SVD and centered LM-head SVD;
3. activation PCA;
4. top-token Monte Carlo model-Fisher;
5. top-token margin directions;
6. random orthonormal control;
7. spectrum concentration, split-half projector overlap, projection KL/token
   flips, and equal-energy perturbation sensitivity.

Large calibration matrices use chunked Gram accumulation instead of retaining
the left singular vectors. Top-token Fisher construction is streamed by token
chunks to avoid materializing an `N × top_k × hidden_dim` tensor.
