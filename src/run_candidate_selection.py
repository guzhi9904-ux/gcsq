from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_rtn_boundary_probe import (
    error_risk_metrics,
    find_decoder_layers,
    resolve_layer_indices,
    temporarily_quantized_block,
)
from run_subspace_probe import (
    capture_final_hidden,
    fisher_and_margin_samples,
    load_calibration_prompts,
    resolve_dtype,
    sample_eigenspace,
    set_seed,
)


SELECTOR_KEYS = [
    "weight_mse",
    "hidden_mse",
    "logit_mse",
    "global_fisher",
    "local_fisher",
    "boundary_mean",
    "boundary_cvar",
    "joint_fisher_boundary",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select equal-cost RTN W4 clipping candidates on calibration data."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def validate_disjoint_data_configs(
    calibration: dict[str, Any],
    test_data: dict[str, Any],
) -> None:
    if calibration.get("source") != "text_file" or test_data.get("source") != "text_file":
        raise ValueError("Candidate selection currently requires explicit text_file splits.")
    if calibration.get("path") != test_data.get("path"):
        return
    if int(calibration.get("chunk_chars", 1200)) != int(test_data.get("chunk_chars", 1200)):
        raise ValueError("Same-file calibration/test splits must use the same chunk_chars.")
    calibration_start = int(calibration.get("skip_prompts", 0))
    calibration_stop = calibration_start + int(calibration.get("max_prompts", 64))
    test_start = int(test_data.get("skip_prompts", 0))
    test_stop = test_start + int(test_data.get("max_prompts", 64))
    if max(calibration_start, test_start) < min(calibration_stop, test_stop):
        raise ValueError(
            "Calibration and test prompt-chunk ranges overlap; candidate selection would leak."
        )


def upper_tail_mean(values: list[float], fraction: float) -> float:
    if not 0 < fraction <= 1:
        raise ValueError("CVaR fraction must be within (0, 1].")
    if not values:
        raise ValueError("Cannot compute an upper-tail mean of an empty list.")
    count = max(1, math.ceil(len(values) * fraction))
    return float(sum(sorted(values, reverse=True)[:count]) / count)


def weighted_module_metric(report: dict[str, Any], metric: str) -> float:
    numerator = 0.0
    denominator = 0
    for module in report["modules"].values():
        count = math.prod(module["shape"])
        numerator += float(module[metric]) * count
        denominator += count
    if denominator == 0:
        raise ValueError("Quantization report contained no parameters.")
    return numerator / denominator


def candidate_scores(
    quantization_report: dict[str, Any],
    metrics: dict[str, Any],
    per_token: dict[str, list[float | int | bool]],
    cvar_fraction: float,
) -> dict[str, float]:
    boundary_values = [float(value) for value in per_token["topk_positive_squared"]]
    global_fisher_values = [float(value) for value in per_token["global_fisher"]]
    return {
        "weight_mse": weighted_module_metric(quantization_report, "weight_mse"),
        "hidden_mse": float(metrics["actual"]["hidden_mse_mean"]),
        "logit_mse": float(metrics["actual"]["logit_mse_mean"]),
        "global_fisher": float(sum(global_fisher_values) / len(global_fisher_values)),
        "local_fisher": float(metrics["actual"]["local_fisher_mean"]),
        "boundary_mean": float(sum(boundary_values) / len(boundary_values)),
        "boundary_cvar": upper_tail_mean(boundary_values, cvar_fraction),
    }


def add_joint_scores(
    candidates: list[dict[str, Any]],
    fisher_weight: float,
    boundary_weight: float,
) -> None:
    def minmax(values: list[float]) -> list[float]:
        minimum = min(values)
        maximum = max(values)
        width = maximum - minimum
        if width <= 1e-20:
            return [0.0 for _ in values]
        return [(value - minimum) / width for value in values]

    fisher = minmax([row["calibration_scores"]["local_fisher"] for row in candidates])
    boundary = minmax([row["calibration_scores"]["boundary_cvar"] for row in candidates])
    for row, fisher_value, boundary_value in zip(candidates, fisher, boundary):
        row["calibration_scores"]["joint_fisher_boundary"] = (
            fisher_weight * fisher_value + boundary_weight * boundary_value
        )


def select_candidate(candidates: list[dict[str, Any]], selector: str) -> dict[str, Any]:
    if selector not in SELECTOR_KEYS:
        raise ValueError(f"Unknown selector: {selector}")
    return min(
        candidates,
        key=lambda row: (
            row["calibration_scores"][selector],
            row["calibration_scores"]["weight_mse"],
            row["clip_ratio"],
        ),
    )


def relative_reduction(baseline: float, candidate: float) -> float | None:
    if baseline <= 0:
        return None
    return (baseline - candidate) / baseline


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0.")
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z**2 / (4 * total**2)
        )
        / denominator
    )
    return center - radius, center + radius


def compact_test_metrics(
    metrics: dict[str, Any],
    per_token: dict[str, list[float | int | bool]],
    cvar_fraction: float,
) -> dict[str, Any]:
    boundary_values = [float(value) for value in per_token["topk_positive_squared"]]
    flips = [bool(value) for value in per_token["flip"]]
    flip_count = sum(flips)
    flip_ci_low, flip_ci_high = wilson_interval(flip_count, len(flips))
    return {
        "token_count": len(flips),
        "token_flip_count": flip_count,
        "kl_mean": float(metrics["actual"]["kl_mean"]),
        "kl_median": float(metrics["actual"]["kl_median"]),
        "kl_max": float(metrics["actual"]["kl_max"]),
        "token_flip_rate": float(metrics["actual"]["token_flip_rate"]),
        "token_flip_rate_ci95_wilson": [flip_ci_low, flip_ci_high],
        "hidden_mse_mean": float(metrics["actual"]["hidden_mse_mean"]),
        "logit_mse_mean": float(metrics["actual"]["logit_mse_mean"]),
        "local_fisher_mean": float(metrics["actual"]["local_fisher_mean"]),
        "boundary_mean": float(sum(boundary_values) / len(boundary_values)),
        "boundary_cvar": upper_tail_mean(boundary_values, cvar_fraction),
    }


def analyze_layer_candidates(
    layer_index: int,
    candidates: list[dict[str, Any]],
    baseline_clip_ratio: float,
    primary_selector: str,
    comparator_selectors: list[str],
    gate_config: dict[str, Any],
) -> dict[str, Any]:
    by_ratio = {round(row["clip_ratio"], 8): row for row in candidates}
    baseline_key = round(baseline_clip_ratio, 8)
    if baseline_key not in by_ratio:
        raise ValueError(f"Baseline clip ratio {baseline_clip_ratio} is not among the candidates.")
    baseline = by_ratio[baseline_key]

    selectors: dict[str, Any] = {}
    for selector in SELECTOR_KEYS:
        selected = select_candidate(candidates, selector)
        test = selected["test"]
        selectors[selector] = {
            "selected_clip_ratio": selected["clip_ratio"],
            "calibration_score": selected["calibration_scores"][selector],
            "test": test,
            "relative_flip_reduction_vs_rtn": relative_reduction(
                baseline["test"]["token_flip_rate"],
                test["token_flip_rate"],
            ),
            "relative_kl_reduction_vs_rtn": relative_reduction(
                baseline["test"]["kl_mean"],
                test["kl_mean"],
            ),
        }

    oracle_flip = min(
        candidates,
        key=lambda row: (
            row["test"]["token_flip_rate"],
            row["test"]["kl_mean"],
            row["clip_ratio"],
        ),
    )
    oracle_kl = min(
        candidates,
        key=lambda row: (
            row["test"]["kl_mean"],
            row["test"]["token_flip_rate"],
            row["clip_ratio"],
        ),
    )
    primary = selectors[primary_selector]
    flip_reduction = primary["relative_flip_reduction_vs_rtn"]
    kl_reduction = primary["relative_kl_reduction_vs_rtn"]
    minimum_flip_reduction = float(gate_config["minimum_relative_flip_reduction"])
    maximum_kl_increase = float(gate_config["maximum_relative_kl_increase"])
    not_worse_than_comparators = all(
        primary["test"]["token_flip_rate"]
        <= selectors[selector]["test"]["token_flip_rate"]
        for selector in comparator_selectors
    )
    strictly_better_than_one_comparator = any(
        primary["test"]["token_flip_rate"]
        < selectors[selector]["test"]["token_flip_rate"]
        for selector in comparator_selectors
    )
    passed = (
        flip_reduction is not None
        and kl_reduction is not None
        and flip_reduction >= minimum_flip_reduction
        and kl_reduction >= -maximum_kl_increase
        and not_worse_than_comparators
        and strictly_better_than_one_comparator
    )
    return {
        "layer_index": layer_index,
        "rtn_baseline": {
            "clip_ratio": baseline_clip_ratio,
            "test": baseline["test"],
        },
        "selectors": selectors,
        "oracle": {
            "best_flip": {
                "clip_ratio": oracle_flip["clip_ratio"],
                "test": oracle_flip["test"],
                "relative_flip_reduction_vs_rtn": relative_reduction(
                    baseline["test"]["token_flip_rate"],
                    oracle_flip["test"]["token_flip_rate"],
                ),
            },
            "best_kl": {
                "clip_ratio": oracle_kl["clip_ratio"],
                "test": oracle_kl["test"],
                "relative_kl_reduction_vs_rtn": relative_reduction(
                    baseline["test"]["kl_mean"],
                    oracle_kl["test"]["kl_mean"],
                ),
            },
        },
        "gate": {
            "primary_selector": primary_selector,
            "comparator_selectors": comparator_selectors,
            "primary_selected_clip_ratio": primary["selected_clip_ratio"],
            "relative_flip_reduction_vs_rtn": flip_reduction,
            "relative_kl_reduction_vs_rtn": kl_reduction,
            "not_worse_than_comparators_on_flip": not_worse_than_comparators,
            "strictly_better_than_one_comparator_on_flip": strictly_better_than_one_comparator,
            "passed": passed,
        },
        "candidates": candidates,
    }


def final_decision(layer_analyses: list[dict[str, Any]], gate_config: dict[str, Any]) -> dict[str, Any]:
    passed_layers = sum(layer["gate"]["passed"] for layer in layer_analyses)
    required = int(gate_config["minimum_passed_layers"])
    oracle_headroom_layers = sum(
        (layer["oracle"]["best_flip"]["relative_flip_reduction_vs_rtn"] or 0)
        >= float(gate_config["minimum_oracle_relative_flip_reduction"])
        for layer in layer_analyses
    )
    return {
        "decision": "GO" if passed_layers >= required else "NO-GO",
        "passed_layers": passed_layers,
        "required_passed_layers": required,
        "oracle_headroom_layers": oracle_headroom_layers,
        "layer_gates": [layer["gate"] for layer in layer_analyses],
        "interpretation": {
            "GO": (
                "The calibration-only primary selector chose equal-cost W4 candidates that "
                "generalized to lower held-out flip risk under the registered guardrails."
            ),
            "NO-GO_with_oracle_headroom": (
                "Better candidates existed on held-out data, but the calibration selector "
                "failed to identify them."
            ),
            "NO-GO_without_oracle_headroom": (
                "The clipping candidate family itself had insufficient held-out headroom; "
                "test rounding or per-linear candidates before rejecting boundary risk."
            ),
        },
    }


def write_summary(result: dict[str, Any], output_dir: Path) -> None:
    primary_selector = result["selection"]["primary_selector"]
    lines = [
        f"# {result['run']['name']}",
        "",
        f"- Evidence level: **{result['run']['evidence_level']}**",
        f"- Model: `{result['model']['id']}`",
        f"- Quantizer: symmetric RTN W{result['quantization']['bits']}A16, "
        f"group size {result['quantization']['group_size']}",
        f"- Primary selector: `{primary_selector}`",
        f"- Final actionability decision: **{result['go_no_go']['decision']}**",
        "",
        "## Calibration-selected candidate performance on held-out test data",
        "",
        "| Layer | RTN ratio | RTN flip | Selected ratio | Selected flip | "
        "Flip reduction | RTN KL | Selected KL | KL reduction | Oracle flip ratio | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def percent(value: float | None) -> str:
        return "NA" if value is None else f"{100 * value:.1f}%"

    for layer in result["layers"]:
        baseline = layer["rtn_baseline"]
        primary = layer["selectors"][primary_selector]
        oracle = layer["oracle"]["best_flip"]
        lines.append(
            f"| {layer['layer_index']} | {baseline['clip_ratio']:.2f} | "
            f"{baseline['test']['token_flip_rate']:.4f} | "
            f"{primary['selected_clip_ratio']:.2f} | "
            f"{primary['test']['token_flip_rate']:.4f} | "
            f"{percent(primary['relative_flip_reduction_vs_rtn'])} | "
            f"{baseline['test']['kl_mean']:.5g} | {primary['test']['kl_mean']:.5g} | "
            f"{percent(primary['relative_kl_reduction_vs_rtn'])} | "
            f"{oracle['clip_ratio']:.2f} | {'PASS' if layer['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## Selector comparison",
            "",
            "| Layer | Selector | Ratio chosen on calibration | Test flip | Test KL |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for layer in result["layers"]:
        for selector, selected in layer["selectors"].items():
            lines.append(
                f"| {layer['layer_index']} | {selector} | "
                f"{selected['selected_clip_ratio']:.2f} | "
                f"{selected['test']['token_flip_rate']:.4f} | "
                f"{selected['test']['kl_mean']:.5g} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- Candidate selection uses calibration data only; held-out test outcomes are never "
            "used to choose a deployable candidate.",
            "- The held-out oracle is diagnostic only and measures candidate-family headroom.",
            "- Candidate scores currently require quantized calibration forwards, so this is an "
            "actionability gate rather than the final efficient PTQ algorithm.",
            "- Only one block is fake-quantized at a time; all-layer accumulation and autoregressive "
            "trajectory divergence remain future stages.",
            "- A single split is pilot evidence. Repeat the registered split/seed configurations "
            "before a paper claim.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_disjoint_data_configs(config["calibration"], config["test_data"])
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

    calibration_prompts = load_calibration_prompts(config["calibration"])
    test_prompts = load_calibration_prompts(config["test_data"])
    print("[2/8] Capturing disjoint FP calibration and test states...", flush=True)
    calibration_hidden, calibration_tokens = capture_final_hidden(
        model,
        tokenizer,
        calibration_prompts,
        max_length=int(config["calibration"]["max_length"]),
        max_hidden_tokens=int(config["calibration"]["max_hidden_tokens"]),
        device=device,
    )
    test_hidden, test_tokens = capture_final_hidden(
        model,
        tokenizer,
        test_prompts,
        max_length=int(config["test_data"]["max_length"]),
        max_hidden_tokens=int(config["test_data"]["max_hidden_tokens"]),
        device=device,
    )

    print("[3/8] Building calibration-only activation/global-Fisher controls...", flush=True)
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

    clip_ratios = [float(value) for value in config["quantization"]["clip_ratios"]]
    cvar_fraction = float(config["selection"]["cvar_fraction"])
    layer_analyses: list[dict[str, Any]] = []
    total_candidates = len(target_layers) * len(clip_ratios)
    candidate_position = 0
    print(
        f"[4/8] Evaluating {total_candidates} equal-cost block-W4 candidates...",
        flush=True,
    )
    for layer_index in target_layers:
        candidates: list[dict[str, Any]] = []
        for clip_ratio in clip_ratios:
            candidate_position += 1
            print(
                f"      candidate {candidate_position}/{total_candidates}: "
                f"layer={layer_index}, clip_ratio={clip_ratio:.2f}",
                flush=True,
            )
            with temporarily_quantized_block(
                decoder_layers[layer_index],
                bits=int(config["quantization"]["bits"]),
                group_size=int(config["quantization"]["group_size"]),
                module_name_filters=list(config["quantization"].get("module_name_filters", [])),
                clip_ratio=clip_ratio,
            ) as quantization_report:
                candidate_calibration_hidden, candidate_calibration_tokens = capture_final_hidden(
                    model,
                    tokenizer,
                    calibration_prompts,
                    max_length=int(config["calibration"]["max_length"]),
                    max_hidden_tokens=int(config["calibration"]["max_hidden_tokens"]),
                    device=device,
                )
                candidate_test_hidden, candidate_test_tokens = capture_final_hidden(
                    model,
                    tokenizer,
                    test_prompts,
                    max_length=int(config["test_data"]["max_length"]),
                    max_hidden_tokens=int(config["test_data"]["max_hidden_tokens"]),
                    device=device,
                )
            if not torch.equal(calibration_tokens, candidate_calibration_tokens):
                raise RuntimeError("Calibration teacher-forcing token alignment changed.")
            if not torch.equal(test_tokens, candidate_test_tokens):
                raise RuntimeError("Test teacher-forcing token alignment changed.")

            calibration_metrics, calibration_per_token = error_risk_metrics(
                calibration_hidden,
                candidate_calibration_hidden,
                lm_head_weight,
                activation_basis,
                global_fisher_basis,
                global_fisher_eigenvalues[: global_fisher_basis.shape[1]],
                top_k=int(config["predictors"]["boundary_top_k"]),
                margin_tau=float(config["predictors"]["margin_tau"]),
                chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
            )
            test_metrics, test_per_token = error_risk_metrics(
                test_hidden,
                candidate_test_hidden,
                lm_head_weight,
                activation_basis,
                global_fisher_basis,
                global_fisher_eigenvalues[: global_fisher_basis.shape[1]],
                top_k=int(config["predictors"]["boundary_top_k"]),
                margin_tau=float(config["predictors"]["margin_tau"]),
                chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
            )
            candidates.append(
                {
                    "clip_ratio": clip_ratio,
                    "calibration_scores": candidate_scores(
                        quantization_report,
                        calibration_metrics,
                        calibration_per_token,
                        cvar_fraction,
                    ),
                    "test": compact_test_metrics(
                        test_metrics,
                        test_per_token,
                        cvar_fraction,
                    ),
                    "quantization": quantization_report,
                }
            )
            del candidate_calibration_hidden, candidate_test_hidden
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        add_joint_scores(
            candidates,
            fisher_weight=float(config["selection"]["joint_fisher_weight"]),
            boundary_weight=float(config["selection"]["joint_boundary_weight"]),
        )
        layer_analyses.append(
            analyze_layer_candidates(
                layer_index,
                candidates,
                baseline_clip_ratio=float(config["quantization"]["baseline_clip_ratio"]),
                primary_selector=str(config["selection"]["primary_selector"]),
                comparator_selectors=list(config["selection"]["comparator_selectors"]),
                gate_config=config["gates"],
            )
        )

    print("[5/8] Applying held-out actionability gates...", flush=True)
    decision = final_decision(layer_analyses, config["gates"])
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
            "calibration_prompt_count": len(calibration_prompts),
            "calibration_tokens": calibration_hidden.shape[0],
            "test_prompt_count": len(test_prompts),
            "test_tokens": test_hidden.shape[0],
            "same_source_file": (
                config["calibration"].get("path") == config["test_data"].get("path")
            ),
            "disjoint_prompt_chunks": (
                int(config["test_data"].get("skip_prompts", 0))
                >= int(config["calibration"].get("skip_prompts", 0))
                + int(config["calibration"].get("max_prompts", 0))
            ),
        },
        "quantization": {
            "method": "symmetric_groupwise_rtn_fake_quantization",
            "bits": int(config["quantization"]["bits"]),
            "activation_bits": 16,
            "group_size": int(config["quantization"]["group_size"]),
            "target_layers": target_layers,
            "clip_ratios": clip_ratios,
            "baseline_clip_ratio": float(config["quantization"]["baseline_clip_ratio"]),
            "one_block_at_a_time": True,
        },
        "predictors": {
            "activation_pca_rank": activation_basis.shape[1],
            "global_fisher_rank": global_fisher_basis.shape[1],
            "global_fisher": fisher_metadata,
            "local_fisher_exact_full_vocabulary": True,
            "boundary_metric": "top-k one-sided positive squared normalized margin displacement",
            "boundary_top_k": int(config["predictors"]["boundary_top_k"]),
            "margin_tau": float(config["predictors"]["margin_tau"]),
        },
        "selection": {
            **config["selection"],
            "all_selectors": SELECTOR_KEYS,
            "test_data_used_for_selection": False,
            "oracle_is_diagnostic_only": True,
        },
        "layers": layer_analyses,
        "go_no_go": decision,
    }

    print("[6/8] Saving candidate and selection results...", flush=True)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print("[7/8] Writing human-readable summary...", flush=True)
    write_summary(result, output_dir)
    print("[8/8] Completed.", flush=True)
    print(
        json.dumps(
            {
                "status": "completed",
                "decision": decision["decision"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
