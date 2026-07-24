from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_rtn_boundary_probe import (
    find_decoder_layers,
    resolve_layer_indices,
    temporarily_quantized_block,
)
from run_subspace_probe import (
    load_calibration_prompts,
    resolve_dtype,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether one-step W4 flip reductions preserve greedy generation trajectories."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def trim_at_eos(token_ids: list[int], eos_token_ids: set[int]) -> list[int]:
    for index, token_id in enumerate(token_ids):
        if token_id in eos_token_ids:
            return token_ids[: index + 1]
    return token_ids


def trajectory_pair_metrics(
    reference: list[int],
    candidate: list[int],
    horizon: int,
    prefix_thresholds: list[int],
) -> dict[str, Any]:
    shared_limit = min(len(reference), len(candidate))
    common_prefix = 0
    while common_prefix < shared_limit and reference[common_prefix] == candidate[common_prefix]:
        common_prefix += 1
    exact_match = reference == candidate
    divergence_observed = not exact_match
    survival_length = horizon if exact_match else common_prefix
    aligned_limit = max(len(reference), len(candidate))
    aligned_matches = sum(
        reference[index] == candidate[index]
        for index in range(shared_limit)
    )
    aligned_agreement = aligned_matches / aligned_limit if aligned_limit else 1.0
    return {
        "reference_length": len(reference),
        "candidate_length": len(candidate),
        "common_prefix_tokens": common_prefix,
        "survival_length": survival_length,
        "first_divergence_position": common_prefix if divergence_observed else None,
        "divergence_observed": divergence_observed,
        "exact_sequence_match": exact_match,
        "first_token_match": (
            bool(reference and candidate and reference[0] == candidate[0])
            if reference or candidate
            else True
        ),
        "aligned_token_agreement": aligned_agreement,
        "prefix_survival": {
            str(threshold): bool(exact_match or common_prefix >= threshold)
            for threshold in prefix_thresholds
        },
    }


def summarize_trajectories(
    rows: list[dict[str, Any]],
    prefix_thresholds: list[int],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("At least one trajectory row is required.")
    survival = [int(row["survival_length"]) for row in rows]
    observed_divergences = [
        int(row["first_divergence_position"])
        for row in rows
        if row["divergence_observed"]
    ]
    return {
        "prompt_count": len(rows),
        "mean_survival_length": float(sum(survival) / len(survival)),
        "median_survival_length": float(statistics.median(survival)),
        "divergence_observed_rate": float(
            sum(bool(row["divergence_observed"]) for row in rows) / len(rows)
        ),
        "exact_sequence_match_rate": float(
            sum(bool(row["exact_sequence_match"]) for row in rows) / len(rows)
        ),
        "first_token_match_rate": float(
            sum(bool(row["first_token_match"]) for row in rows) / len(rows)
        ),
        "mean_aligned_token_agreement": float(
            sum(float(row["aligned_token_agreement"]) for row in rows) / len(rows)
        ),
        "mean_first_divergence_when_observed": (
            float(sum(observed_divergences) / len(observed_divergences))
            if observed_divergences
            else None
        ),
        "prefix_survival_rate": {
            str(threshold): float(
                sum(bool(row["prefix_survival"][str(threshold)]) for row in rows)
                / len(rows)
            )
            for threshold in prefix_thresholds
        },
    }


def paired_bootstrap_mean_difference(
    primary: list[float],
    baseline: list[float],
    repeats: int,
    seed: int,
) -> dict[str, float]:
    if len(primary) != len(baseline) or not primary:
        raise ValueError("Paired bootstrap inputs must have the same non-zero length.")
    if repeats <= 0:
        raise ValueError("Bootstrap repeats must be positive.")
    differences = torch.tensor(primary, dtype=torch.float64) - torch.tensor(
        baseline, dtype=torch.float64
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    indices = torch.randint(
        0,
        differences.numel(),
        (repeats, differences.numel()),
        generator=generator,
    )
    bootstrap_means = differences[indices].mean(dim=1)
    quantiles = torch.quantile(
        bootstrap_means,
        torch.tensor([0.025, 0.975], dtype=torch.float64),
    )
    return {
        "mean_difference": float(differences.mean().item()),
        "ci95_low": float(quantiles[0].item()),
        "ci95_high": float(quantiles[1].item()),
        "repeats": repeats,
    }


def relative_improvement(baseline: float, primary: float) -> float | None:
    if baseline <= 0:
        return None
    return (primary - baseline) / baseline


def compare_variants(
    primary_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    prefix_threshold: int,
    bootstrap_repeats: int,
    seed: int,
) -> dict[str, Any]:
    primary_survival = [float(row["survival_length"]) for row in primary_rows]
    baseline_survival = [float(row["survival_length"]) for row in baseline_rows]
    primary_prefix = [
        float(row["prefix_survival"][str(prefix_threshold)]) for row in primary_rows
    ]
    baseline_prefix = [
        float(row["prefix_survival"][str(prefix_threshold)]) for row in baseline_rows
    ]
    survival_bootstrap = paired_bootstrap_mean_difference(
        primary_survival,
        baseline_survival,
        repeats=bootstrap_repeats,
        seed=seed,
    )
    prefix_bootstrap = paired_bootstrap_mean_difference(
        primary_prefix,
        baseline_prefix,
        repeats=bootstrap_repeats,
        seed=seed + 1,
    )
    primary_mean = sum(primary_survival) / len(primary_survival)
    baseline_mean = sum(baseline_survival) / len(baseline_survival)
    return {
        "mean_survival_relative_improvement": relative_improvement(
            baseline_mean, primary_mean
        ),
        "survival_length_paired_bootstrap": survival_bootstrap,
        "prefix_threshold": prefix_threshold,
        "prefix_survival_rate_gain": prefix_bootstrap["mean_difference"],
        "prefix_survival_paired_bootstrap": prefix_bootstrap,
    }


def apply_trajectory_gate(
    boundary_vs_rtn: dict[str, Any],
    boundary_vs_fisher: dict[str, Any],
    gate_config: dict[str, Any],
) -> dict[str, Any]:
    rtn_relative = boundary_vs_rtn["mean_survival_relative_improvement"]
    fisher_relative = boundary_vs_fisher["mean_survival_relative_improvement"]
    rtn_ci_low = boundary_vs_rtn["survival_length_paired_bootstrap"]["ci95_low"]
    fisher_ci_low = boundary_vs_fisher["survival_length_paired_bootstrap"]["ci95_low"]
    checks = {
        "mean_survival_improvement_vs_rtn": (
            rtn_relative is not None
            and rtn_relative
            >= float(gate_config["minimum_mean_survival_relative_improvement_vs_rtn"])
        ),
        "prefix_rate_gain_vs_rtn": (
            boundary_vs_rtn["prefix_survival_rate_gain"]
            >= float(gate_config["minimum_prefix_rate_gain_vs_rtn"])
        ),
        "positive_survival_ci_vs_rtn": (
            not bool(gate_config["require_positive_bootstrap_ci_vs_rtn"])
            or rtn_ci_low > 0
        ),
        "mean_survival_improvement_vs_fisher": (
            fisher_relative is not None
            and fisher_relative
            >= float(gate_config["minimum_mean_survival_relative_improvement_vs_fisher"])
        ),
        "positive_survival_ci_vs_fisher": (
            not bool(gate_config["require_positive_bootstrap_ci_vs_fisher"])
            or fisher_ci_low > 0
        ),
    }
    return {
        "decision": "GO" if all(checks.values()) else "NO-GO",
        "checks": checks,
        "thresholds": gate_config,
        "boundary_vs_rtn": boundary_vs_rtn,
        "boundary_vs_fisher": boundary_vs_fisher,
        "scope": (
            "A GO only shows that the Layer-27 boundary-selected clipping candidate "
            "preserves greedy FP prefixes better than the registered controls."
        ),
    }


def prepare_generation_prompts(
    tokenizer: Any,
    prompts: list[str],
    prompt_prefix: str,
    apply_chat_template: bool,
) -> list[str]:
    prepared = [prompt_prefix + prompt for prompt in prompts]
    if not apply_chat_template:
        return prepared
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("apply_chat_template=true but the tokenizer has no chat template.")
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prepared
    ]


@torch.inference_mode()
def generate_continuations(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    max_input_length: int,
    max_new_tokens: int,
    batch_size: int,
    add_special_tokens: bool,
) -> list[list[int]]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    eos_config = model.generation_config.eos_token_id
    if eos_config is None:
        eos_config = tokenizer.eos_token_id
    eos_token_ids = (
        {int(value) for value in eos_config}
        if isinstance(eos_config, (list, tuple, set))
        else {int(eos_config)}
    )
    continuations: list[list[int]] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
            add_special_tokens=add_special_tokens,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=list(eos_token_ids),
        )
        continuation_start = input_ids.shape[1]
        for row in output[:, continuation_start:].detach().cpu().tolist():
            continuations.append(trim_at_eos([int(value) for value in row], eos_token_ids))
    return continuations


def write_summary(result: dict[str, Any], output_dir: Path) -> None:
    lines = [
        f"# {result['run']['name']}",
        "",
        f"- Evidence level: **{result['run']['evidence_level']}**",
        f"- Model: `{result['model']['id']}`",
        f"- Decoding: greedy, maximum {result['generation']['max_new_tokens']} new tokens",
        f"- Target layer: {result['quantization']['target_layer']}",
        f"- Final trajectory decision: **{result['go_no_go']['decision']}**",
        "",
        "## Greedy trajectory agreement with FP",
        "",
        "| Variant | Clip ratio | Mean protected prefix | Median | Exact match | "
        "First-token match | Prefix@16 | Prefix@32 | Prefix@64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in result["variants"]:
        summary = variant["summary"]

        def prefix(threshold: int) -> str:
            value = summary["prefix_survival_rate"].get(str(threshold))
            return "NA" if value is None else f"{value:.3f}"

        lines.append(
            f"| {variant['name']} | {variant['clip_ratio']:.2f} | "
            f"{summary['mean_survival_length']:.2f} | "
            f"{summary['median_survival_length']:.1f} | "
            f"{summary['exact_sequence_match_rate']:.3f} | "
            f"{summary['first_token_match_rate']:.3f} | "
            f"{prefix(16)} | {prefix(32)} | {prefix(64)} |"
        )

    comparisons = result["comparisons"]
    lines.extend(
        [
            "",
            "## Registered comparisons",
            "",
            "| Comparison | Mean-prefix relative gain | Mean-prefix difference 95% CI | "
            f"Prefix@{comparisons['boundary_vs_rtn']['prefix_threshold']} gain |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, comparison in comparisons.items():
        relative = comparison["mean_survival_relative_improvement"]
        bootstrap = comparison["survival_length_paired_bootstrap"]
        lines.append(
            f"| {name} | {'NA' if relative is None else f'{100 * relative:.1f}%'} | "
            f"[{bootstrap['ci95_low']:.2f}, {bootstrap['ci95_high']:.2f}] | "
            f"{100 * comparison['prefix_survival_rate_gain']:.1f} pp |"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- This measures exact greedy-prefix preservation, not semantic answer quality.",
            "- An exact early EOS match is treated as divergence-free through the registered horizon.",
            "- Only Layer 27 is fake-quantized; all-layer error accumulation is not measured.",
            "- The boundary-selected ratio was fixed by the prior candidate-selection experiment.",
            "- A GO is required before implementing trajectory-aware rounding; a NO-GO rejects "
            "the current boundary-method pivot.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["run"]["seed"])
    set_seed(seed)
    device_name = config["model"]["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(device_name)
    dtype = resolve_dtype(config["model"]["dtype"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config["run"]["output_root"]) / f"{timestamp}_{config['run']['name']}"
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output_dir / "config.yaml")

    print(f"[1/7] Loading {config['model']['id']} from local files...", flush=True)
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
    decoder_layers = find_decoder_layers(model)
    target_layer = resolve_layer_indices(
        [int(config["quantization"]["target_layer"])],
        len(decoder_layers),
    )[0]

    print("[2/7] Preparing held-out trajectory prompts...", flush=True)
    raw_prompts = load_calibration_prompts(config["trajectory_data"])
    prompts = prepare_generation_prompts(
        tokenizer,
        raw_prompts,
        prompt_prefix=str(config["trajectory_data"].get("prompt_prefix", "")),
        apply_chat_template=bool(config["trajectory_data"].get("apply_chat_template", False)),
    )
    add_special_tokens = not bool(
        config["trajectory_data"].get("apply_chat_template", False)
    )
    generation = config["generation"]
    prefix_thresholds = [int(value) for value in generation["prefix_thresholds"]]

    print("[3/7] Generating the FP greedy reference trajectories...", flush=True)
    reference = generate_continuations(
        model,
        tokenizer,
        prompts,
        device=device,
        max_input_length=int(generation["max_input_length"]),
        max_new_tokens=int(generation["max_new_tokens"]),
        batch_size=int(generation["batch_size"]),
        add_special_tokens=add_special_tokens,
    )

    print("[4/7] Generating registered W4 trajectory variants...", flush=True)
    variant_results: list[dict[str, Any]] = []
    per_prompt_output: dict[str, Any] = {
        "prompt_hashes": [
            hashlib.sha256(prompt.encode("utf-8")).hexdigest() for prompt in prompts
        ],
        "reference_token_ids": reference,
        "variants": {},
    }
    for index, variant in enumerate(config["variants"], start=1):
        name = str(variant["name"])
        clip_ratio = float(variant["clip_ratio"])
        print(
            f"      variant {index}/{len(config['variants'])}: "
            f"{name}, clip_ratio={clip_ratio:.2f}",
            flush=True,
        )
        with temporarily_quantized_block(
            decoder_layers[target_layer],
            bits=int(config["quantization"]["bits"]),
            group_size=int(config["quantization"]["group_size"]),
            module_name_filters=list(config["quantization"].get("module_name_filters", [])),
            clip_ratio=clip_ratio,
        ) as quantization_report:
            candidate = generate_continuations(
                model,
                tokenizer,
                prompts,
                device=device,
                max_input_length=int(generation["max_input_length"]),
                max_new_tokens=int(generation["max_new_tokens"]),
                batch_size=int(generation["batch_size"]),
                add_special_tokens=add_special_tokens,
            )
        rows = [
            trajectory_pair_metrics(
                reference_row,
                candidate_row,
                horizon=int(generation["max_new_tokens"]),
                prefix_thresholds=prefix_thresholds,
            )
            for reference_row, candidate_row in zip(reference, candidate)
        ]
        variant_results.append(
            {
                "name": name,
                "clip_ratio": clip_ratio,
                "role": variant["role"],
                "summary": summarize_trajectories(rows, prefix_thresholds),
                "quantization": quantization_report,
                "per_prompt": rows,
            }
        )
        per_prompt_output["variants"][name] = {
            "candidate_token_ids": candidate,
            "metrics": rows,
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[5/7] Computing paired trajectory comparisons and gates...", flush=True)
    by_role = {variant["role"]: variant for variant in variant_results}
    boundary = by_role["boundary"]
    rtn = by_role["rtn"]
    fisher = by_role["fisher"]
    bootstrap_repeats = int(config["statistics"]["bootstrap_repeats"])
    comparison_threshold = int(config["statistics"]["comparison_prefix_threshold"])
    boundary_vs_rtn = compare_variants(
        boundary["per_prompt"],
        rtn["per_prompt"],
        prefix_threshold=comparison_threshold,
        bootstrap_repeats=bootstrap_repeats,
        seed=seed + 501,
    )
    boundary_vs_fisher = compare_variants(
        boundary["per_prompt"],
        fisher["per_prompt"],
        prefix_threshold=comparison_threshold,
        bootstrap_repeats=bootstrap_repeats,
        seed=seed + 701,
    )
    gate = apply_trajectory_gate(
        boundary_vs_rtn,
        boundary_vs_fisher,
        config["gates"],
    )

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
            "source": config["trajectory_data"]["source"],
            "path": config["trajectory_data"].get("path"),
            "skip_prompts": int(config["trajectory_data"].get("skip_prompts", 0)),
            "prompt_count": len(prompts),
            "prompt_hashes": per_prompt_output["prompt_hashes"],
        },
        "generation": {
            "decoding": "greedy",
            "do_sample": False,
            "temperature": 0,
            "max_input_length": int(generation["max_input_length"]),
            "max_new_tokens": int(generation["max_new_tokens"]),
            "batch_size": int(generation["batch_size"]),
            "prefix_thresholds": prefix_thresholds,
        },
        "quantization": {
            "method": "symmetric_groupwise_rtn_fake_quantization",
            "bits": int(config["quantization"]["bits"]),
            "activation_bits": 16,
            "group_size": int(config["quantization"]["group_size"]),
            "target_layer": target_layer,
            "one_block_at_a_time": True,
        },
        "variants": variant_results,
        "comparisons": {
            "boundary_vs_rtn": boundary_vs_rtn,
            "boundary_vs_fisher": boundary_vs_fisher,
        },
        "go_no_go": gate,
    }

    print("[6/7] Saving trajectory metrics and token traces...", flush=True)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    with (output_dir / "per_prompt_trajectories.json").open("w", encoding="utf-8") as handle:
        json.dump(per_prompt_output, handle, ensure_ascii=False)
    write_summary(result, output_dir)
    print("[7/7] Completed.", flush=True)
    print(
        json.dumps(
            {
                "status": "completed",
                "decision": gate["decision"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
