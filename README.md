# GCSQ Experiments

Reproducible GO/NO-GO experiments for generation-aware LLM quantization.

The repository contains both a hidden-space subspace diagnostic and a real
group-wise RTN W4A16 probe. The latter tests whether token-local Fisher and
logit-boundary risk predict actual quantization damage better than hidden MSE,
activation PCA, and a global Fisher approximation.

The next actionability stage uses calibration-only scores to choose among
equal-cost clipping-based W4 candidates, then evaluates the frozen choice on
non-overlapping held-out text.

## Current evidence

The globally fixed-projector hypothesis is a smoke-level NO-GO on OPT-125M
and OPT-1.3B. The Qwen2.5-7B-Instruct pilot is prepared to determine whether
that result persists at the target scale.

- `EXPERIMENT_PLAN.md`: pre-registered hypotheses and gates.
- `INITIAL_FINDINGS.md`: existing small-model findings.
- `RESEARCH_DIRECTION.md`: revised mechanism and paper claim after the 7B pilot.
- `SERVER_GUIDE.md`: Linux server setup and Qwen2.5-7B run instructions.
- `configs/pilot_qwen25_7b_instruct.yaml`: target pilot configuration.
- `src/run_subspace_probe.py`: subspace spectroscopy runner.
- `src/run_rtn_boundary_probe.py`: one-block-at-a-time real RTN W4 mechanism probe.
- `src/run_candidate_selection.py`: calibration-to-test W4 candidate selector.
- `src/run_trajectory_relevance.py`: greedy first-divergence relevance test.
- `tests/test_probe_math.py`: mathematical and implementation checks.

## Quick start on a Linux server

```bash
bash scripts/create_conda_env.sh
conda activate gcsq
bash scripts/download_qwen25_7b.sh
python scripts/prepare_wikitext.py
bash scripts/run_qwen25_7b.sh
```

After the subspace pilot, run the real-W4 mechanism gate:

```bash
bash scripts/run_rtn_boundary_qwen25_7b.sh 2>&1 | tee rtn_boundary_qwen7b.log
```

If that mechanism gate passes, run:

```bash
bash scripts/run_candidate_selection_qwen25_7b.sh 2>&1 \
  | tee candidate_selection_qwen7b.log
```

The final pivot gate compares the registered Layer-27 candidates on real greedy
rollouts:

```bash
bash scripts/run_trajectory_relevance_qwen25_7b.sh 2>&1 \
  | tee trajectory_relevance_qwen7b.log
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

## What the RTN boundary probe computes

The new pilot loads the BF16 model once and quantizes decoder blocks 0, 14, and
27 one at a time. Every `torch.nn.Linear` weight in the selected block is
fake-quantized with symmetric group-wise RTN W4 (group size 128), evaluated on
held-out teacher-forced WikiText tokens, and then restored exactly.

For the induced final-hidden error it measures:

- exact full-vocabulary KL, logit MSE, and top-1 token flips;
- hidden MSE and activation-PCA error energy;
- a calibration-global low-rank Fisher score;
- exact token-local softmax Fisher quadratic error;
- top-1/top-2 and top-k margin-normalized adverse boundary displacement;
- Spearman correlation with KL and AUROC/AUPRC for token flips.

The runner writes `results.json`, optional per-token scores, and `summary.md`.
Its GO/NO-GO decision is a mechanism gate only; it does not claim that RTN is a
new quantizer or that downstream generation has improved.

## What the candidate-selection probe computes

For blocks 0, 14, and 27, it constructs seven equal-format W4 candidates with
clipping ratios from 0.70 to 1.00. It selects one candidate per block using only
calibration scores:

- weight, hidden, or logit MSE;
- calibration-global and exact token-local Fisher;
- mean or top-10% one-sided boundary risk;
- a normalized Fisher plus tail-boundary objective.

The selected candidate is then evaluated on disjoint test prompt chunks. A
held-out oracle is reported only to measure candidate-family headroom and is
never used as a deployable selector. This stage tests whether boundary
information is actionable; it is not yet the final efficient trajectory-aware
quantizer.

## What the trajectory-relevance probe computes

The probe freezes the three Layer-27 clipping candidates already selected by
the prior experiment: RTN 1.00, local-Fisher 0.95, and boundary/global-Fisher
0.90. It generates greedy continuations from 64 new prompts and compares each
W4 continuation with the FP continuation.

It reports the protected prefix before first divergence, exact and first-token
agreement, Prefix@1/4/8/16/32/64, and paired bootstrap confidence intervals.
This is the final gate before trajectory-aware rounding. It measures exact
trajectory preservation, not semantic answer quality.
