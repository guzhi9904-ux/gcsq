# GCSQ Initial Experimental Findings

## Decision

**Current decision: NO-GO for the original globally fixed subspace
construction; conditional GO for a token/state-conditioned curvature
direction.**

This is a smoke-level decision, not a paper-level conclusion. The tested model
is OPT-1.3B rather than a target 7B instruction model, and no real W4 error has
yet been measured.

## What was executed

- Stage 0 mathematical sanity: all three unit tests passed.
- Final normalized hidden states from a locally available OPT-1.3B model.
- 1,024 calibration tokens from the local WikiText-2 training text.
- Candidate spaces: LM-head SVD, centered LM-head SVD, activation PCA,
  top-token model-Fisher, token margin, and random control.
- Exact full-vocabulary KL and token-flip measurements.
- Equal-norm perturbations inside and outside each rank-10% projector.
- Independent random split-half stability at rank 5% and rank 10%.
- Rank-10% stability was repeated with seeds 17 and 29.

## Main result

| Test | Activation PCA | Model Fisher | Token margin | Pre-registered target |
|---|---:|---:|---:|---:|
| `r90 / d` | 0.152 | 0.126–0.129 | 0.139 | <= 0.15 preferred |
| Rank-10% split overlap, seed 17 | 0.451 | 0.381 | 0.418 | >= 0.80 |
| Rank-10% split overlap, seed 29 | 0.450 | 0.352 | 0.420 | >= 0.80 |
| Inside/complement KL ratio | 1.51–1.56 | 5.78–5.84 | 6.40–6.82 | >= 3.0 |
| Rank-10% projection KL, seed 17 | **1.235** | 3.371 | 2.621 | Lower is better |

LM-head SVD is not low-rank in the required sense: `r90 / d = 0.711`
(`0.746` after row centering). Its rank-10% projection KL is about `3.05`,
also worse than activation PCA.

## Interpretation

The experiment supports a weaker statement:

> At a given state, output curvature is anisotropic, and Fisher/margin-derived
> directions are much more damaging than their complements under equal-energy
> perturbations.

It does **not** support the original stronger statement:

> A single stable, globally shared low-rank projector can preserve most
> generation-relevant information across states.

The failure is not merely marginal. Fisher and margin overlap are below 0.43
under both seeds, far below both the 0.80 GO threshold and the 0.60 immediate
NO-GO threshold specified for a target pilot. The same spaces also fail the
projection-sufficiency test against activation PCA.

These observations are mutually consistent. Per-state softmax curvature can be
strongly low-rank while its dominant orientation rotates substantially between
tokens. Aggregating such local directions yields a concentrated spectrum, but
the estimated top projector is sample-dependent and is not a sufficient linear
representation of the hidden state.

## Why Stage 2 was not started

The protocol permits a real-W4 implementation only after spectral
concentration and calibration stability both pass. Stability failed
decisively. Entering W4 implementation now would create a high risk of
post-hoc method tuning around a failed premise.

The local Qwen2.5 cache contains tokenizer/configuration files but not complete
weight shards, so the originally proposed Qwen smoke test cannot be run
offline. OPT-125M and OPT-1.3B were used only to obtain falsification evidence
without downloading new assets.

## Recommended pivot

Do not implement `8-bit S_g + 4-bit S_r` with one global `P_g`.

The most defensible next hypothesis is a **structured conditional metric**:

1. approximate the per-token logit Fisher or top-1/top-2 margin curvature;
2. compress it into a deployment-compatible structure such as per-layer
   diagonal-plus-low-rank, blockwise Kronecker, or a small mixture of
   projectors;
3. use it to score **actual W4 weight-error directions**, rather than projecting
   the hidden state itself;
4. require the structured score to predict real-W4 KL better than activation
   MSE/GPTQ Hessian under a matched metadata and runtime budget.

The cheapest next discriminating test is a mixture-of-projectors diagnostic:
cluster calibration tokens by top-token identity, entropy, or hidden-state
cluster; then measure held-out within-cluster projector stability. Proceed only
if a very small number of clusters raises overlap above 0.75 without large
routing/storage overhead.

## Reproduction

```powershell
C:\Users\GZ\.conda\envs\ptq\python.exe -m unittest discover -s gcsq_experiments/tests -v

C:\Users\GZ\.conda\envs\ptq\python.exe gcsq_experiments/src/run_subspace_probe.py `
  --config gcsq_experiments/configs/smoke_opt13b_wikitext1024_rank10.yaml

C:\Users\GZ\.conda\envs\ptq\python.exe gcsq_experiments/src/run_subspace_probe.py `
  --config gcsq_experiments/configs/smoke_opt13b_wikitext1024_rank10_seed29.yaml
```
