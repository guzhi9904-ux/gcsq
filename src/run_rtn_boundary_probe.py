from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_subspace_probe import (
    capture_final_hidden,
    fisher_and_margin_samples,
    find_backbone,
    load_calibration_prompts,
    resolve_dtype,
    sample_eigenspace,
    set_seed,
    tensor_stats,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether token-local boundary risk predicts real RTN W4 damage."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    backbone = find_backbone(model)
    for name in ("layers", "h", "blocks"):
        layers = getattr(backbone, name, None)
        if isinstance(layers, (torch.nn.ModuleList, list, tuple)):
            return layers
    raise RuntimeError("Could not locate decoder layers on the causal LM backbone.")


def resolve_layer_indices(requested: list[int], layer_count: int) -> list[int]:
    resolved: list[int] = []
    for index in requested:
        normalized = index if index >= 0 else layer_count + index
        if normalized < 0 or normalized >= layer_count:
            raise ValueError(f"Layer index {index} is invalid for a {layer_count}-layer model.")
        if normalized not in resolved:
            resolved.append(normalized)
    if not resolved:
        raise ValueError("At least one target layer is required.")
    return resolved


@torch.inference_mode()
def rtn_quantize_weight(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    clip_ratio: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    if bits < 2 or bits > 8:
        raise ValueError("RTN bits must be between 2 and 8.")
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if not 0 < clip_ratio <= 1:
        raise ValueError("clip_ratio must be within (0, 1].")
    if weight.ndim != 2:
        raise ValueError(f"Expected a matrix weight, got shape {tuple(weight.shape)}.")

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    quantized = torch.empty_like(weight)
    squared_error = 0.0
    max_abs_error = 0.0
    element_count = weight.numel()
    group_count = 0
    zero_scale_groups = 0

    for start in range(0, weight.shape[1], group_size):
        stop = min(start + group_size, weight.shape[1])
        source = weight[:, start:stop].float()
        absmax = source.abs().amax(dim=1, keepdim=True)
        zero_scale_groups += int(absmax.eq(0).sum().item())
        clip_threshold = absmax * clip_ratio
        scale = (clip_threshold / qmax).clamp_min(torch.finfo(torch.float32).tiny)
        clipped_source = source.clamp(-clip_threshold, clip_threshold)
        integers = torch.round(clipped_source / scale).clamp(qmin, qmax)
        dequantized = integers * scale
        quantized[:, start:stop].copy_(dequantized.to(weight.dtype))
        error = dequantized - source
        squared_error += float(error.square().sum().item())
        max_abs_error = max(max_abs_error, float(error.abs().max().item()))
        group_count += source.shape[0]

    return quantized, {
        "bits": bits,
        "group_size": group_size,
        "clip_ratio": clip_ratio,
        "qmin": qmin,
        "qmax": qmax,
        "groups": group_count,
        "zero_scale_groups": zero_scale_groups,
        "weight_mse": squared_error / max(element_count, 1),
        "max_abs_error": max_abs_error,
    }


@contextmanager
def temporarily_quantized_block(
    block: torch.nn.Module,
    bits: int,
    group_size: int,
    module_name_filters: list[str],
    clip_ratio: float = 1.0,
) -> Iterator[dict[str, Any]]:
    originals: list[tuple[torch.nn.Linear, torch.Tensor]] = []
    module_reports: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            for name, module in block.named_modules():
                if not isinstance(module, torch.nn.Linear):
                    continue
                if module_name_filters and not any(pattern in name for pattern in module_name_filters):
                    continue
                original = module.weight.detach().clone()
                quantized, report = rtn_quantize_weight(
                    original,
                    bits=bits,
                    group_size=group_size,
                    clip_ratio=clip_ratio,
                )
                module.weight.copy_(quantized)
                originals.append((module, original))
                module_reports[name] = {
                    **report,
                    "shape": list(module.weight.shape),
                    "dtype": str(module.weight.dtype),
                }
        if not originals:
            raise RuntimeError("No Linear modules matched the configured block filters.")
        yield {
            "module_count": len(originals),
            "parameter_count": sum(module.weight.numel() for module, _ in originals),
            "modules": module_reports,
        }
    finally:
        with torch.inference_mode():
            for module, original in originals:
                module.weight.copy_(original)
        originals.clear()


def _rankdata(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().double().cpu().flatten()
    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    ranks = torch.empty_like(values)
    start = 0
    while start < values.numel():
        stop = start + 1
        while stop < values.numel() and sorted_values[stop] == sorted_values[start]:
            stop += 1
        average_rank = 0.5 * ((start + 1) + stop)
        ranks[order[start:stop]] = average_rank
        start = stop
    return ranks


def spearman_correlation(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if left.numel() != right.numel() or left.numel() < 2:
        raise ValueError("Spearman inputs must have the same length of at least two.")
    left_rank = _rankdata(left)
    right_rank = _rankdata(right)
    left_centered = left_rank - left_rank.mean()
    right_centered = right_rank - right_rank.mean()
    denominator = left_centered.norm() * right_centered.norm()
    if denominator <= 0:
        return None
    return float((left_centered @ right_centered / denominator).item())


def binary_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    scores = scores.detach().double().cpu().flatten()
    labels = labels.detach().bool().cpu().flatten()
    positives = int(labels.sum().item())
    negatives = labels.numel() - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = _rankdata(scores)
    positive_rank_sum = ranks[labels].sum()
    auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return float(auc.item())


def binary_auprc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    scores = scores.detach().double().cpu().flatten()
    labels = labels.detach().bool().cpu().flatten()
    positives = int(labels.sum().item())
    if positives == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    ordered_labels = labels[order].double()
    cumulative_positives = torch.cumsum(ordered_labels, dim=0)
    precision = cumulative_positives / torch.arange(1, labels.numel() + 1, dtype=torch.double)
    return float(precision[ordered_labels.bool()].mean().item())


def _finite_mean(values: torch.Tensor) -> float:
    finite = values[torch.isfinite(values)]
    return float(finite.mean().item()) if finite.numel() else float("nan")


@torch.inference_mode()
def error_risk_metrics(
    reference_hidden: torch.Tensor,
    candidate_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    activation_basis: torch.Tensor,
    global_fisher_basis: torch.Tensor,
    global_fisher_eigenvalues: torch.Tensor,
    top_k: int,
    margin_tau: float,
    chunk_tokens: int,
) -> tuple[dict[str, Any], dict[str, list[float | int | bool]]]:
    if reference_hidden.shape != candidate_hidden.shape:
        raise ValueError("Reference and candidate hidden-state shapes must match.")
    if top_k < 2:
        raise ValueError("top_k must be at least two.")

    names = [
        "kl",
        "flip",
        "hidden_mse",
        "logit_mse",
        "activation_energy",
        "global_fisher",
        "local_fisher",
        "top1_top2_adverse",
        "top1_top2_squared",
        "topk_adverse",
        "topk_squared",
        "topk_positive_squared",
        "top1_top2_margin",
        "entropy",
        "boundary_crossing_topk",
    ]
    rows: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    fisher_weights = global_fisher_eigenvalues.float().clamp_min(0)
    fisher_weights = fisher_weights / fisher_weights.sum().clamp_min(1e-12)

    for start in range(0, reference_hidden.shape[0], chunk_tokens):
        reference = reference_hidden[start : start + chunk_tokens]
        candidate = candidate_hidden[start : start + chunk_tokens]
        error = candidate.float() - reference.float()
        reference_logits = (reference @ lm_head_weight.T).float()
        candidate_logits = (candidate @ lm_head_weight.T).float()
        delta_logits = candidate_logits - reference_logits
        logp = F.log_softmax(reference_logits, dim=-1)
        logq = F.log_softmax(candidate_logits, dim=-1)
        probabilities = logp.exp()
        kl = (probabilities * (logp - logq)).sum(dim=-1)
        reference_winner = reference_logits.argmax(dim=-1)
        candidate_winner = candidate_logits.argmax(dim=-1)

        expected_delta = (probabilities * delta_logits).sum(dim=-1)
        delta_variance = (probabilities * delta_logits.square()).sum(dim=-1) - expected_delta.square()
        local_fisher = 0.5 * delta_variance.clamp_min(0)

        top_values, top_indices = torch.topk(
            reference_logits, k=min(top_k, reference_logits.shape[-1]), dim=-1
        )
        top_delta = delta_logits.gather(1, top_indices)
        margins = (top_values[:, :1] - top_values[:, 1:]).clamp_min(0)
        adverse_shift = top_delta[:, 1:] - top_delta[:, :1]
        normalized_adverse = adverse_shift / (margins + margin_tau)
        normalized_squared = adverse_shift.square() / (margins.square() + margin_tau**2)
        normalized_positive_squared = (
            F.relu(adverse_shift).square() / (margins.square() + margin_tau**2)
        )

        activation_projection = error @ activation_basis.float()
        fisher_projection = error @ global_fisher_basis.float()

        rows["kl"].append(kl)
        rows["flip"].append(reference_winner.ne(candidate_winner))
        rows["hidden_mse"].append(error.square().mean(dim=-1))
        rows["logit_mse"].append(delta_logits.square().mean(dim=-1))
        rows["activation_energy"].append(activation_projection.square().mean(dim=-1))
        rows["global_fisher"].append(
            (fisher_projection.square() * fisher_weights.unsqueeze(0)).sum(dim=-1)
        )
        rows["local_fisher"].append(local_fisher)
        rows["top1_top2_adverse"].append(normalized_adverse[:, 0])
        rows["top1_top2_squared"].append(normalized_squared[:, 0])
        rows["topk_adverse"].append(normalized_adverse.max(dim=-1).values)
        rows["topk_squared"].append(normalized_squared.max(dim=-1).values)
        rows["topk_positive_squared"].append(normalized_positive_squared.max(dim=-1).values)
        rows["top1_top2_margin"].append(margins[:, 0])
        rows["entropy"].append(-(probabilities * logp).sum(dim=-1))
        rows["boundary_crossing_topk"].append(normalized_adverse.max(dim=-1).values.ge(1))

    tensors = {name: torch.cat(parts).detach().cpu() for name, parts in rows.items()}
    predictors = [
        "hidden_mse",
        "logit_mse",
        "activation_energy",
        "global_fisher",
        "local_fisher",
        "top1_top2_adverse",
        "top1_top2_squared",
        "topk_adverse",
        "topk_squared",
        "topk_positive_squared",
    ]
    prediction = {
        name: {
            "spearman_kl": spearman_correlation(tensors[name], tensors["kl"]),
            "flip_auroc": binary_auroc(tensors[name], tensors["flip"]),
            "flip_auprc": binary_auprc(tensors[name], tensors["flip"]),
            "score_stats": tensor_stats(tensors[name].float()),
        }
        for name in predictors
    }
    crossing = tensors["boundary_crossing_topk"].bool()
    flips = tensors["flip"].bool()
    summary = {
        "token_count": tensors["kl"].numel(),
        "actual": {
            "kl_mean": _finite_mean(tensors["kl"]),
            "kl_median": float(tensors["kl"].median().item()),
            "kl_max": float(tensors["kl"].max().item()),
            "token_flip_rate": float(flips.float().mean().item()),
            "hidden_mse_mean": _finite_mean(tensors["hidden_mse"]),
            "logit_mse_mean": _finite_mean(tensors["logit_mse"]),
            "local_fisher_mean": _finite_mean(tensors["local_fisher"]),
            "top1_top2_margin": tensor_stats(tensors["top1_top2_margin"].float()),
        },
        "prediction": prediction,
        "topk_boundary_crossing": {
            "predicted_rate": float(crossing.float().mean().item()),
            "agreement_with_actual_flip": float(crossing.eq(flips).float().mean().item()),
        },
    }
    serializable_rows = {
        name: [
            bool(value) if tensors[name].dtype == torch.bool else float(value)
            for value in tensors[name].tolist()
        ]
        for name in names
    }
    return summary, serializable_rows


def evaluate_gate(layer_results: list[dict[str, Any]], gates: dict[str, Any]) -> dict[str, Any]:
    minimum_spearman_gain = float(gates["minimum_spearman_gain_over_hidden_mse"])
    minimum_auroc_gain = float(gates["minimum_auroc_gain_over_global_fisher"])
    minimum_passed_layers = int(gates["minimum_passed_layers"])
    boundary_names = [
        "top1_top2_adverse",
        "top1_top2_squared",
        "topk_adverse",
        "topk_squared",
    ]
    decisions: list[dict[str, Any]] = []

    for result in layer_results:
        prediction = result["metrics"]["prediction"]
        boundary_by_spearman = max(
            boundary_names,
            key=lambda name: prediction[name]["spearman_kl"]
            if prediction[name]["spearman_kl"] is not None
            else -math.inf,
        )
        boundary_by_auroc = max(
            boundary_names,
            key=lambda name: prediction[name]["flip_auroc"]
            if prediction[name]["flip_auroc"] is not None
            else -math.inf,
        )
        boundary_spearman = prediction[boundary_by_spearman]["spearman_kl"]
        hidden_spearman = prediction["hidden_mse"]["spearman_kl"]
        boundary_auroc = prediction[boundary_by_auroc]["flip_auroc"]
        global_auroc = prediction["global_fisher"]["flip_auroc"]
        spearman_gain = (
            boundary_spearman - hidden_spearman
            if boundary_spearman is not None and hidden_spearman is not None
            else None
        )
        auroc_gain = (
            boundary_auroc - global_auroc
            if boundary_auroc is not None and global_auroc is not None
            else None
        )
        passed = (
            spearman_gain is not None
            and auroc_gain is not None
            and spearman_gain >= minimum_spearman_gain
            and auroc_gain >= minimum_auroc_gain
        )
        decisions.append(
            {
                "layer_index": result["layer_index"],
                "best_boundary_spearman_metric": boundary_by_spearman,
                "best_boundary_auroc_metric": boundary_by_auroc,
                "spearman_gain_over_hidden_mse": spearman_gain,
                "auroc_gain_over_global_fisher": auroc_gain,
                "passed": passed,
            }
        )

    passed_layers = sum(decision["passed"] for decision in decisions)
    return {
        "decision": "GO" if passed_layers >= minimum_passed_layers else "NO-GO",
        "passed_layers": passed_layers,
        "required_passed_layers": minimum_passed_layers,
        "thresholds": {
            "minimum_spearman_gain_over_hidden_mse": minimum_spearman_gain,
            "minimum_auroc_gain_over_global_fisher": minimum_auroc_gain,
        },
        "layers": decisions,
        "scope": (
            "Mechanism gate only. A GO permits scale/rounding optimization experiments; "
            "it is not evidence that a new quantizer improves downstream generation."
        ),
    }


def write_summary(result: dict[str, Any], output_dir: Path) -> None:
    lines = [
        f"# {result['run']['name']}",
        "",
        f"- Evidence level: **{result['run']['evidence_level']}**",
        f"- Model: `{result['model']['id']}`",
        f"- Quantizer: symmetric RTN W{result['quantization']['bits']}A16, "
        f"group size {result['quantization']['group_size']}",
        f"- Final mechanism decision: **{result['go_no_go']['decision']}**",
        "",
        "## Real W4 damage and predictor quality",
        "",
        "| Layer | KL | Flip rate | MSE rho | Global-Fisher rho | Local-Fisher rho | "
        "Best boundary rho | Best boundary AUROC | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    decision_by_layer = {
        row["layer_index"]: row for row in result["go_no_go"]["layers"]
    }
    for layer in result["layers"]:
        prediction = layer["metrics"]["prediction"]
        decision = decision_by_layer[layer["layer_index"]]
        boundary_name = decision["best_boundary_spearman_metric"]
        auroc_name = decision["best_boundary_auroc_metric"]

        def fmt(value: float | None) -> str:
            return "NA" if value is None else f"{value:.3f}"

        lines.append(
            f"| {layer['layer_index']} | {layer['metrics']['actual']['kl_mean']:.4g} | "
            f"{layer['metrics']['actual']['token_flip_rate']:.3f} | "
            f"{fmt(prediction['hidden_mse']['spearman_kl'])} | "
            f"{fmt(prediction['global_fisher']['spearman_kl'])} | "
            f"{fmt(prediction['local_fisher']['spearman_kl'])} | "
            f"{fmt(prediction[boundary_name]['spearman_kl'])} | "
            f"{fmt(prediction[auroc_name]['flip_auroc'])} | "
            f"{'PASS' if decision['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This experiment injects real group-wise symmetric RTN W4 errors into one "
            "Transformer block at a time and restores the full-precision weights after each run.",
            "- All predictor metrics are evaluated on held-out teacher-forced tokens.",
            "- Local Fisher is the exact full-vocabulary softmax quadratic form at the final hidden state.",
            "- Boundary scores normalize the adverse logit-margin displacement by the original token margin.",
            "- A GO only justifies implementing an offline boundary-risk rounding/scale selector.",
            "- A NO-GO means the proposed boundary mechanism did not outperform simple MSE/global-curvature "
            "predictors under the pre-registered thresholds.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["run"]["seed"])
    set_seed(seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    device_name = config["model"]["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(device_name)
    dtype = resolve_dtype(config["model"]["dtype"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config["run"]["output_root"]) / f"{timestamp}_{config['run']['name']}"
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output_dir / "config.yaml")

    print(f"[1/8] Loading {config['model']['id']} from local files...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["id"],
        local_files_only=bool(config["model"]["local_files_only"]),
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["id"],
        local_files_only=bool(config["model"]["local_files_only"]),
        trust_remote_code=False,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    lm_head_weight = model.get_output_embeddings().weight.detach()
    decoder_layers = find_decoder_layers(model)
    target_layers = resolve_layer_indices(
        [int(index) for index in config["quantization"]["target_layers"]],
        len(decoder_layers),
    )

    print("[2/8] Capturing calibration hidden states...", flush=True)
    calibration_prompts = load_calibration_prompts(config["calibration"])
    calibration_hidden, _ = capture_final_hidden(
        model,
        tokenizer,
        calibration_prompts,
        max_length=int(config["calibration"]["max_length"]),
        max_hidden_tokens=int(config["calibration"]["max_hidden_tokens"]),
        device=device,
    )
    rank = min(
        max(1, round(calibration_hidden.shape[-1] * float(config["predictors"]["rank_ratio"]))),
        calibration_hidden.shape[0] - 1,
    )
    activation_basis, _ = sample_eigenspace(
        calibration_hidden,
        max_rank=rank,
        center=True,
        gram_chunk_rows=int(config["predictors"]["gram_chunk_rows"]),
    )
    fisher_samples, _, fisher_metadata = fisher_and_margin_samples(
        calibration_hidden,
        lm_head_weight,
        top_tokens=int(config["predictors"]["global_fisher_top_tokens"]),
        fisher_samples_per_token=int(config["predictors"]["global_fisher_samples_per_token"]),
        margin_competitors=1,
        chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
        seed=seed + 101,
    )
    global_fisher_basis, global_fisher_eigenvalues = sample_eigenspace(
        fisher_samples,
        max_rank=rank,
        center=False,
        gram_chunk_rows=int(config["predictors"]["gram_chunk_rows"]),
    )
    del fisher_samples

    print("[3/8] Capturing held-out full-precision hidden states...", flush=True)
    evaluation_prompts = load_calibration_prompts(config["evaluation_data"])
    reference_hidden, reference_next_tokens = capture_final_hidden(
        model,
        tokenizer,
        evaluation_prompts,
        max_length=int(config["evaluation_data"]["max_length"]),
        max_hidden_tokens=int(config["evaluation_data"]["max_hidden_tokens"]),
        device=device,
    )
    layer_results: list[dict[str, Any]] = []
    token_rows: dict[str, Any] = {}

    print(f"[4/8] Running real RTN W4 on layers {target_layers}...", flush=True)
    for position, layer_index in enumerate(target_layers, start=1):
        print(
            f"      layer {layer_index} ({position}/{len(target_layers)}): quantize, forward, restore",
            flush=True,
        )
        with temporarily_quantized_block(
            decoder_layers[layer_index],
            bits=int(config["quantization"]["bits"]),
            group_size=int(config["quantization"]["group_size"]),
            module_name_filters=list(config["quantization"].get("module_name_filters", [])),
        ) as quantization_report:
            candidate_hidden, candidate_next_tokens = capture_final_hidden(
                model,
                tokenizer,
                evaluation_prompts,
                max_length=int(config["evaluation_data"]["max_length"]),
                max_hidden_tokens=int(config["evaluation_data"]["max_hidden_tokens"]),
                device=device,
            )
        if not torch.equal(reference_next_tokens, candidate_next_tokens):
            raise RuntimeError("Teacher-forcing token alignment changed between FP and W4 runs.")
        metrics, per_token = error_risk_metrics(
            reference_hidden,
            candidate_hidden,
            lm_head_weight,
            activation_basis,
            global_fisher_basis,
            global_fisher_eigenvalues[: global_fisher_basis.shape[1]],
            top_k=int(config["predictors"]["boundary_top_k"]),
            margin_tau=float(config["predictors"]["margin_tau"]),
            chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
        )
        layer_results.append(
            {
                "layer_index": layer_index,
                "quantization": quantization_report,
                "metrics": metrics,
            }
        )
        if bool(config["evaluation"].get("save_per_token_scores", True)):
            token_rows[str(layer_index)] = per_token
        del candidate_hidden
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[5/8] Applying pre-registered GO/NO-GO gates...", flush=True)
    gate_result = evaluate_gate(layer_results, config["gates"])
    result = {
        "run": {
            "name": config["run"]["name"],
            "evidence_level": config["run"]["evidence_level"],
            "timestamp": timestamp,
            "seed": seed,
        },
        "model": {
            "id": config["model"]["id"],
            "dtype": config["model"]["dtype"],
            "device": str(device),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "decoder_layer_count": len(decoder_layers),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "data": {
            "calibration_source": config["calibration"]["source"],
            "calibration_prompt_count": len(calibration_prompts),
            "calibration_tokens": calibration_hidden.shape[0],
            "evaluation_source": config["evaluation_data"]["source"],
            "evaluation_prompt_count": len(evaluation_prompts),
            "evaluation_tokens": reference_hidden.shape[0],
            "held_out_by_prompt_skip": (
                config["calibration"].get("path") == config["evaluation_data"].get("path")
                and int(config["evaluation_data"].get("skip_prompts", 0))
                >= int(config["calibration"].get("skip_prompts", 0))
                + int(config["calibration"].get("max_prompts", 0))
            ),
            "next_token_id_stats": tensor_stats(reference_next_tokens.float()),
        },
        "quantization": {
            "method": "symmetric_groupwise_rtn_fake_quantization",
            "bits": int(config["quantization"]["bits"]),
            "activation_bits": 16,
            "group_size": int(config["quantization"]["group_size"]),
            "target_layers": target_layers,
            "one_block_at_a_time": True,
            "weights_restored_after_each_run": True,
        },
        "predictors": {
            "activation_pca_rank": activation_basis.shape[1],
            "global_fisher_rank": global_fisher_basis.shape[1],
            "global_fisher": fisher_metadata,
            "local_fisher_exact_full_vocabulary": True,
            "boundary_top_k": int(config["predictors"]["boundary_top_k"]),
            "margin_tau": float(config["predictors"]["margin_tau"]),
        },
        "layers": layer_results,
        "go_no_go": gate_result,
    }

    print("[6/8] Saving JSON and per-token diagnostics...", flush=True)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    if token_rows:
        with (output_dir / "per_token_scores.json").open("w", encoding="utf-8") as handle:
            json.dump(token_rows, handle, ensure_ascii=False)

    print("[7/8] Writing human-readable summary...", flush=True)
    write_summary(result, output_dir)
    print("[8/8] Completed.", flush=True)
    print(
        json.dumps(
            {
                "status": "completed",
                "decision": gate_result["decision"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
