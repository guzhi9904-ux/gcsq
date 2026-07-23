from pathlib import Path

import torch
import yaml


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "pilot_qwen25_7b_instruct.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    model_path = project_root / config["model"]["id"]
    data_path = project_root / config["calibration"]["path"]
    missing = []
    if not (model_path / "config.json").is_file():
        missing.append(str(model_path / "config.json"))
    if not any(model_path.glob("*.safetensors")) and not any(model_path.glob("*.bin")):
        missing.append(f"model weight files under {model_path}")
    if not data_path.is_file():
        missing.append(str(data_path))
    if missing:
        raise SystemExit("Missing required inputs:\n- " + "\n- ".join(missing))

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; the default 7B configuration requires a CUDA GPU.")

    properties = torch.cuda.get_device_properties(0)
    total_gib = properties.total_memory / 1024**3
    print(f"GPU: {properties.name}")
    print(f"GPU memory: {total_gib:.1f} GiB")
    print(f"Model: {model_path}")
    print(f"Calibration data: {data_path}")
    if total_gib < 22:
        print("WARNING: less than 22 GiB GPU memory; the full-BF16 runner may run out of memory.")


if __name__ == "__main__":
    main()
