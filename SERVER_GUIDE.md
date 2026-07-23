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

## Important scope

This pilot measures FP16 hidden-space geometry and perturbation sensitivity. It
does not run RTN, GPTQ, AWQ, or any real W4 quantizer. Real RTN W4A16 should be
implemented only after the pre-registered stability gates pass.
