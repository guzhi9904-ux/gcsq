# Research Direction After the Qwen2.5-7B Pilot

## Decision on the original hypothesis

The fixed global generation-critical subspace is no longer the primary paper
hypothesis. On Qwen2.5-7B-Instruct, activation PCA was comparatively sufficient
for representation projection, whereas Fisher and token-margin directions were
locally sensitive but failed the pre-registered split-half stability gate.
LM-head SVD was neither sufficiently low-rank nor projection-faithful.

The working interpretation is:

> Generation sensitivity is real, but it may be token- and context-conditioned
> rather than a single stable global projector.

## Current mechanism hypothesis

For a reference top-1 token `y` and competitor `j`, define the full-precision
logit margin

```text
m[t,j] = z[t,y] - z[t,j] > 0.
```

If quantization induces final-hidden error `epsilon[t]`, then

```text
delta_m[t,j] = (w[y] - w[j])^T epsilon[t].
```

A competitor crosses the original decision boundary when

```text
(delta_z[t,j] - delta_z[t,y]) / (m[t,j] + tau) >= 1.
```

The RTN boundary probe tests whether this token-local normalized displacement
predicts real W4 KL and top-1 flips better than hidden MSE, activation-PCA error
energy, or a calibration-global Fisher approximation.

The exact local softmax quadratic is

```text
0.5 * epsilon[t]^T F[t] epsilon[t]

F[t] = W_lm^T (diag(p[t]) - p[t] p[t]^T) W_lm.
```

It is computed without materializing `F[t]`, using the probability-weighted
variance of the induced full-vocabulary logit change.

## What this experiment can and cannot establish

A positive result establishes only that the local boundary/curvature geometry
is a useful diagnostic of real RTN error. It does not yet establish a novel
quantizer. Because the diagnostic observes the propagated quantized hidden
error, reviewers can correctly describe it as post-hoc unless the next stage
uses a full-precision, layer-local surrogate to select weights before measuring
the quantized output.

A negative result means that the boundary-risk pivot should stop before
expensive GPTQ/AWQ integration.

## Required next method after a GO

The next implementation must choose RTN scale, clipping, or rounding candidates
offline using a layer-local boundary-risk surrogate:

```text
delta_m[t,j] approximately
    a[l,t,j]^T delta_W[l] x[l,t],

a[l,t,j] =
    J[l_to_final,t]^T (w[y] - w[j]).
```

The vectors `a[l,t,j]` can be obtained by backpropagation without explicitly
forming the downstream Jacobian. The research distinction from average
Fisher/Kronecker objectives must come from token-specific margin normalization
and tail-risk aggregation, such as a top quantile or CVaR, rather than merely
renaming a gradient-weighted reconstruction loss.

The deployed output must remain standard W4 weights with no online projector or
token-dependent routing. Otherwise systems overhead will dominate the paper.

## Paper-level claim if all stages pass

The intended paper is not “LM-head SVD finds a critical subspace.” The intended
claim is:

> Global hidden-space importance averages away context-dependent decision
> geometry. Quantization failures concentrate on low-margin token states, and
> an offline tail-aware boundary objective can reduce those failures at the
> same W4 format and inference cost.

This claim requires real all-layer W4 results, strong curvature-aware baselines,
held-out calibration distributions, autoregressive first-divergence metrics,
and downstream generation tasks. The present runner is only the mechanism gate
that decides whether implementing that method is justified.

## Actionability bridge

Before implementing layer-local boundary gradients, the candidate-selection
probe tests whether the objective can make a prospective decision at all. It
constructs equal-cost clipping-based W4 candidates, scores them on calibration
data, freezes the selected ratio, and evaluates it on disjoint test data.

The primary registered selector combines normalized exact-local-Fisher and
top-10% one-sided boundary risk. It must reduce held-out flips relative to
standard RTN without materially increasing KL, and it must beat hidden-MSE and
local-Fisher candidate selection on at least two of three blocks. The held-out
oracle distinguishes insufficient candidate headroom from selector failure.

Clipping selection is not the proposed paper method. A successful actionability
gate only justifies replacing full candidate forwards with a layer-local
gradient surrogate and expanding the search variables to per-linear scale and
rounding.

## Final trajectory relevance gate

The first candidate-selection split produced meaningful held-out headroom only
for Layer 27. Ratio 0.90 reduced teacher-forced flips relative to RTN, but global
Fisher selected the same candidate and local Fisher selected ratio 0.95 with a
competitive KL/flip trade-off. Therefore boundary-aware PTQ is not yet
justified.

The final pivot gate holds these ratios fixed and compares their greedy
continuations with FP. The method direction continues only if the
boundary-selected ratio preserves significantly longer exact prefixes than
both RTN and the local-Fisher candidate under prompt-paired bootstrap. Failure
means token-level post-hoc boundary predictiveness did not translate into a
distinct trajectory-preservation advantage.
