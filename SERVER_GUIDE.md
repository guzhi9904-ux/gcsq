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

## Environment

Use Python 3.10 or 3.11. Install a CUDA-compatible PyTorch build first, then:

```bash
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The default configuration loads the full model in BF16 on one GPU. A GPU with
24 GB or more memory is recommended. The current runner does not yet implement
multi-GPU `device_map` or CPU offload.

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

## Important scope

This pilot measures FP16 hidden-space geometry and perturbation sensitivity. It
does not run RTN, GPTQ, AWQ, or any real W4 quantizer. Real RTN W4A16 should be
implemented only after the pre-registered stability gates pass.
