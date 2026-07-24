# Qwen2.5-7B-Instruct Server Guide

## Recommended repository layout

Clone this repository directly as the server-side `gcsq` directory:

```text
gcsq/
├── configs/
├── data/
├── models/
│   └── qwen2/
│       └── qwen-2.5-instruct-7b/
├── results/
├── scripts/
├── src/
└── tests/
```

Model weights, generated calibration text, and raw results are intentionally
excluded by `.gitignore`.

## Conda environment

Create and activate the checked environment:

```bash
bash scripts/create_conda_env.sh
conda activate gcsq
```

Equivalent manual commands:

```bash
conda env create --file environment.yml
conda run --name gcsq python -m pip install \
  torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu126
conda activate gcsq
```

The target server image is Ubuntu 22.04 with Python 3.11, PyTorch 2.8.0,
CUDA 12.6, cuDNN 9, and an RTX 4090 24 GB GPU. `environment.yml` creates only
the lightweight Conda environment and project dependencies. The setup script
then installs the matching official PyTorch wheel.

Nothing is downloaded merely by cloning the repository. Downloads start only
when the environment setup or model/data scripts are explicitly executed.

Verify that the activated environment sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The default configuration loads the full model in BF16 on one GPU. A GPU with
24 GB or more memory is recommended. The current runner does not yet implement
multi-GPU `device_map` or CPU offload. The experiment output records the active
Conda environment name.

## Download the model

```bash
bash scripts/download_qwen25_7b.sh
```

This resolves to:

```text
models/qwen2/qwen-2.5-instruct-7b
```

For an authenticated Hugging Face account, run `hf auth login` first. To pin a
reproducible model revision:

```bash
MODEL_REVISION=<full-commit-hash> bash scripts/download_qwen25_7b.sh
```

Record that full commit hash with the experiment output.

## Prepare WikiText-2

```bash
python scripts/prepare_wikitext.py
```

This creates:

```text
data/wikitext2_train.txt
```

## Run the pilot

```bash
bash scripts/run_qwen25_7b.sh
```

or:

```bash
python src/run_subspace_probe.py --config configs/pilot_qwen25_7b_instruct.yaml
```

Each run is written to a new timestamped directory under `results/`.
The wrapper first checks the model files, calibration file, CUDA availability,
and visible GPU memory.

## Run the real RTN W4 boundary-risk probe

After the existing subspace pilot completes:

```bash
tmux new -s gcsq-rtn
conda activate gcsq
cd /path/to/gcsq
bash scripts/run_rtn_boundary_qwen25_7b.sh 2>&1 | tee rtn_boundary_qwen7b.log
```

Detach from tmux with `Ctrl-b`, then `d`. Reattach with:

```bash
tmux attach -t gcsq-rtn
```

The default probe:

- uses non-overlapping WikiText chunks for calibration and evaluation;
- quantizes blocks 0, 14, and 27 one at a time;
- applies symmetric group-wise RTN W4 with group size 128 to every Linear in
  the selected block;
- restores the original BF16 block before moving to the next block;
- evaluates 512 held-out tokens with exact full-vocabulary output metrics.

Output appears under:

```text
results/<timestamp>_qwen25_7b_rtn_w4_boundary_probe/
```

The main files are `summary.md`, `results.json`, and
`per_token_scores.json`. Send back `summary.md` and the `go_no_go` section from
`results.json` for review.

## Run the calibration-to-test candidate selector

After the real-W4 mechanism probe reports GO:

```bash
conda activate gcsq
cd /path/to/gcsq
bash scripts/run_candidate_selection_qwen25_7b.sh 2>&1 \
  | tee candidate_selection_qwen7b.log
```

The default actionability pilot evaluates 21 candidates: seven clipping ratios
for each of blocks 0, 14, and 27. Every candidate runs on both calibration and
held-out prompt chunks, so it is intentionally slower than the previous
three-candidate mechanism probe. It loads the 7B model only once and restores
the BF16 block after every candidate.

Results are written under:

```text
results/<timestamp>_qwen25_7b_w4_candidate_selection_seed17/
```

Send back `summary.md` and the `go_no_go` object from `results.json`. A GO means
the calibration-only selector generalized to held-out data; it does not yet
establish all-layer or trajectory-level gains.

## Run the Layer-27 greedy trajectory gate

After reviewing the candidate-selection result:

```bash
conda activate gcsq
cd /path/to/gcsq
bash scripts/run_trajectory_relevance_qwen25_7b.sh 2>&1 \
  | tee trajectory_relevance_qwen7b.log
```

The runner generates one FP reference plus three Layer-27 W4 variants for 64
held-out prompts, using greedy decoding and at most 64 new tokens. It is a
generation workload rather than a teacher-forced forward pass, so use tmux and
expect it to run longer than the original mechanism probe.

Results appear under:

```text
results/<timestamp>_qwen25_7b_layer27_trajectory_relevance/
```

Send back `summary.md` and `go_no_go` from `results.json`.

## Important scope

The first runner measures BF16 hidden-space geometry and perturbation
sensitivity. The second runner uses real RTN fake-quantized W4 weights, but only
one block at a time under teacher forcing. It is designed to validate the
boundary-risk mechanism before implementing a complete all-layer quantizer.
