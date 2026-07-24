# GCSQ GO / NO-GO Experimental Protocol

## 1. Research question

The experiment does **not** assume a globally fixed “generation-critical
subspace.” It tests the narrower empirical claim:

> For a fixed model, layer, calibration distribution, and decoding regime, the
> output-loss curvature may have a stable low-rank eigenspace that predicts
> sensitivity to realistic quantization errors better than LM-head SVD or
> activation PCA.

The first stage focuses on the final normalized hidden state and final
Transformer block. Earlier layers require a downstream Jacobian and are out of
scope until this stage passes.

## 2. Hypotheses

### H1 — spectral concentration

The model-Fisher or token-margin spectrum decays substantially faster than a
flat spectrum:

- `r90 / d <= 0.15`, or
- `r95 / d <= 0.30`.

Here `rX` is the minimum number of eigen-directions explaining X% of the
estimated curvature trace.

### H2 — calibration stability

Independent halves of the calibration set produce similar rank-`k`
projectors:

`overlap(P1, P2) = Tr(P1 P2) / k >= 0.80`.

### H3 — sensitivity separation

At equal perturbation norm, perturbations inside the Fisher/margin subspace
cause at least 3x the KL divergence of perturbations in its orthogonal
complement, and exceed random and activation-PCA controls.

### H4 — relevance to real quantization

In Stage 2, the proposed subspace must explain and reduce errors induced by a
real W4 quantizer. Gaussian or projected hidden noise alone cannot establish
this claim.

## 3. Staged protocol

### Stage 0 — mathematical and implementation sanity

- Synthetic softmax-KL second-order check.
- Projector orthogonality and complement checks.
- Exact bit-budget calculations.
- Deterministic seeds and JSON-serializable outputs.

**Pass condition:** all unit tests pass.

### Stage 1A — real-model spectroscopy

Model order:

1. `Qwen/Qwen2.5-0.5B` smoke test on the available 8 GB GPU.
2. `Qwen/Qwen2.5-7B-Instruct` formal pilot with suitable memory/offload.
3. A second model family only after the 7B pilot passes.

Subspaces:

1. LM-head top-SVD;
2. row-centered LM-head SVD;
3. activation PCA;
4. top-token approximation to model Fisher;
5. token-margin subspace;
6. random orthonormal control.

Metrics:

- `r90`, `r95`, `r99`;
- split-half projector overlap;
- projection KL and top-1 token flip rate for ranks 5%, 10%, and 20%;
- equal-energy in-subspace versus complement KL and token flip rate.

The smoke configuration may subsample LM-head rows and calibration tokens for
runtime. Every approximation must be recorded in `results.json`.

### Stage 1B — robustness

- calibration split halves;
- general text versus task prompts;
- teacher-forcing versus self-generated trajectories;
- sensitivity to top-token truncation and random seed;
- BOS/frequency-direction ablation.

**Proceed to Stage 2 only if:**

- H1 and H2 pass on the 7B pilot;
- Fisher or margin beats both LM-SVD and activation PCA;
- the conclusion is stable under at least two seeds/calibration splits.

### Stage 2 — real W4 error

Backends:

- RTN W4A16;
- one stronger backend, initially GPTQ or AWQ.

Start with the last block. Capture the induced final hidden error and compare:

- actual KL and token flips;
- quadratic prediction `epsilon^T G epsilon`;
- error energy in each candidate subspace;
- oracle error shaping at a matched byte budget.

Because Stage 1 rejected the globally fixed Fisher/margin projector on
Qwen2.5-7B, Stage 2 also tests a narrower contextual-risk pivot:

- symmetric group-wise RTN W4, one decoder block at a time;
- held-out teacher-forced tokens;
- exact token-local softmax Fisher quadratic;
- margin-normalized top-1/top-2 and top-k adverse boundary displacement;
- predictor correlation with exact KL and AUROC/AUPRC for token flips.

The pivot passes its mechanism gate only when a boundary score improves
Spearman correlation over hidden MSE by at least 0.15 and token-flip AUROC over
the global Fisher predictor by at least 0.10 on all three pre-registered
early/middle/final blocks.

### Stage 2B - prospective W4 candidate selection

The mechanism score must next make a calibration-only choice that generalizes
to non-overlapping test data. For each early/middle/final block, construct
equal-cost symmetric RTN W4 candidates with clipping ratios
`[0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]`.

Compare selectors based on weight/hidden/logit MSE, exact local Fisher, mean
one-sided boundary risk, top-10% boundary CVaR, and normalized
Fisher-plus-boundary risk. The primary selector and its weights are registered
before test evaluation. Report a held-out oracle only to quantify candidate
headroom.

Proceed to a layer-local scale/rounding optimizer only if the primary selector:

- reduces held-out token flips by at least 15% relative to clip-ratio-1 RTN;
- increases held-out KL by no more than 2%;
- beats hidden-MSE and local-Fisher candidate selection on flip rate;
- passes on at least two of the three registered blocks.

### Stage 2C - greedy trajectory relevance

The candidate-selection pilot found useful clipping headroom only in the final
block. Before developing boundary-aware rounding, test whether the observed
teacher-forced flip reduction preserves actual greedy prefixes.

Freeze the three registered Layer-27 candidates from Stage 2B:

- clip ratio `1.00`: standard RTN;
- clip ratio `0.95`: local-Fisher selection;
- clip ratio `0.90`: boundary/global-Fisher selection.

Generate from 64 held-out prompts with `do_sample=false` for at most 64 new
tokens. Compare each continuation with the FP greedy continuation using:

- first-divergence position and protected-prefix length;
- exact-sequence and first-token agreement;
- prefix survival at 1, 4, 8, 16, 32, and 64 tokens;
- prompt-paired bootstrap confidence intervals.

Proceed to trajectory-aware rounding only if the ratio-0.90 candidate improves
mean protected-prefix length by at least 20% over RTN and 5% over the
local-Fisher candidate, improves Prefix@32 by at least five percentage points
over RTN, and both paired mean-prefix confidence intervals exclude zero.

### Stage 3 — matched-budget quantization

The primary comparison must count:

- quantized weights;
- scales and zero-points;
- projector/basis storage;
- low-rank or high-precision branches;
- padding/alignment and indices.

`8-bit critical + 4-bit residual` is **not** a W4 comparison because its
average precision is `4 + 4f` bits before metadata. One exact four-bit example
is 20% at 8-bit plus 80% at 3-bit, again before metadata.

Primary baselines:

- RTN, GPTQ, AWQ;
- ResQ / activation PCA;
- CoQuant-style local output-error subspace where reproducible;
- LFQ;
- GuidedQuant or KronQ;
- random subspace and real-error SVD oracle.

### Stage 4 — generation and systems

Formal models must be instruction-tuned when generation tasks are evaluated.

Metrics:

- WikiText/C4 perplexity as guardrails;
- GSM8K/AIME, HumanEval/MBPP, IFEval;
- first-divergence position under greedy decoding;
- pass@k with fixed seeds and bootstrap confidence intervals;
- prefill/decode latency, memory, and calibration GPU-hours.

MT-Bench is auxiliary only because judge variance can obscure small gains.

## 4. Decision policy

### Immediate NO-GO

Stop the current method if any of the following holds on the 7B pilot:

- Fisher/margin `r90 > 0.30d`;
- split overlap below 0.60;
- sensitivity ratio below 1.5x;
- no consistent advantage over activation PCA;
- oracle matched-budget KL improvement below 10%;
- deployment requires more than 10% decode overhead for less than 1 percentage
  point of downstream gain.

### Conditional GO

Proceed to a full implementation only if:

- `r90 <= 0.15d` or `r95 <= 0.30d`;
- split overlap at rank 10% is at least 0.80;
- equal-energy sensitivity separation is at least 3x;
- real-W4 oracle shaping reduces KL/token flips by at least 20–25% over
  activation PCA at the same byte budget;
- at least one automatically scored generation task improves by about one
  absolute point with a confidence interval excluding zero.

## 5. Evidence labeling

Results are labeled as one of:

- `synthetic`: mathematical sanity only;
- `smoke`: real model, reduced scale or approximated computation;
- `pilot`: target-scale model, limited benchmark coverage;
- `formal`: target models, matched budgets, multiple tasks and uncertainty.

Only `formal` results may support a paper-level claim.
