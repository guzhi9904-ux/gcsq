from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


SMOKE_PROMPTS = [
    "Explain why the sky appears blue during the day and red near sunset.",
    "A farmer has 17 sheep and all but 9 run away. How many remain? Show the reasoning.",
    "Write a Python function that returns the longest increasing subsequence length.",
    "Summarize the trade-offs between post-training quantization and quantization-aware training.",
    "Translate into Chinese: Reliable evaluation requires matched budgets and reproducible baselines.",
    "请解释为什么低比特量化误差会在自回归生成过程中累积。",
    "Given a table orders(id, user_id, amount), write SQL for total spend per user.",
    "Prove that the sum of the first n odd positive integers is n squared.",
    "What are the main causes of overfitting, and how can validation detect it?",
    "Implement binary search and state its time and space complexity.",
    "Describe the difference between probability calibration and classification accuracy.",
    "A model predicts tokens with probabilities 0.6, 0.3, and 0.1. Compute its entropy.",
    "Explain residual connections in a Transformer to a graduate student.",
    "List three failure modes of using hidden-state MSE as a proxy for generation quality.",
    "Write a concise unit test for a matrix projection routine.",
    "How does a small next-token error alter a long autoregressive rollout?",
]


def load_calibration_prompts(calibration_config: dict[str, Any]) -> list[str]:
    source = calibration_config.get("source", "builtin_smoke_prompts")
    skip_prompts = int(calibration_config.get("skip_prompts", 0))
    max_prompts = int(calibration_config.get("max_prompts", 64))
    if source == "builtin_smoke_prompts":
        return SMOKE_PROMPTS[skip_prompts : skip_prompts + max_prompts]
    if source == "text_file":
        path = Path(calibration_config["path"])
        text = path.read_text(encoding="utf-8", errors="replace")
        compact = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        chunk_chars = int(calibration_config.get("chunk_chars", 1200))
        prompts = [
            compact[start : start + chunk_chars]
            for start in range(0, len(compact), chunk_chars)
            if compact[start : start + chunk_chars].strip()
        ]
        if not prompts:
            raise ValueError(f"No non-empty calibration text found in {path}")
        selected = prompts[skip_prompts : skip_prompts + max_prompts]
        if not selected:
            raise ValueError(
                f"No prompts remain after skip_prompts={skip_prompts}; "
                f"only {len(prompts)} chunks were available from {path}"
            )
        return selected
    raise ValueError(f"Unsupported calibration source: {source}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe candidate generation-sensitive subspaces.")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def tensor_stats(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float().cpu()
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
    }


def effective_rank_thresholds(eigenvalues: torch.Tensor) -> dict[str, int | float]:
    values = eigenvalues.detach().double().clamp_min(0).cpu()
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0:
        return {"r90": 0, "r95": 0, "r99": 0, "effective_rank": 0.0}
    cumulative = torch.cumsum(values, dim=0) / total

    def threshold_rank(target: float) -> int:
        return int(torch.searchsorted(cumulative, torch.tensor(target, dtype=cumulative.dtype)).item() + 1)

    probabilities = values / values.sum()
    entropy = -(probabilities[probabilities > 0] * probabilities[probabilities > 0].log()).sum()
    return {
        "r90": threshold_rank(0.90),
        "r95": threshold_rank(0.95),
        "r99": threshold_rank(0.99),
        "effective_rank": float(entropy.exp()),
    }


def projector_overlap(basis_a: torch.Tensor, basis_b: torch.Tensor) -> float:
    if basis_a.shape != basis_b.shape:
        raise ValueError(f"Basis shapes must match, got {basis_a.shape} and {basis_b.shape}")
    k = basis_a.shape[1]
    if k == 0:
        return 0.0
    cross = basis_a.float().T @ basis_b.float()
    return float(cross.square().sum().item() / k)


def average_bits(high_bits: float, low_bits: float, high_fraction: float) -> float:
    if not 0 <= high_fraction <= 1:
        raise ValueError("high_fraction must be within [0, 1]")
    return high_bits * high_fraction + low_bits * (1 - high_fraction)


def softmax_kl_quadratic(
    weight: torch.Tensor,
    hidden: torch.Tensor,
    epsilon: torch.Tensor,
) -> torch.Tensor:
    logits = hidden @ weight.T
    probabilities = torch.softmax(logits.float(), dim=-1)
    weighted_second_moment = (probabilities.unsqueeze(-1) * weight.float().unsqueeze(0)).transpose(1, 2)
    weighted_second_moment = weighted_second_moment @ weight.float().unsqueeze(0)
    mean_weight = probabilities @ weight.float()
    fisher = weighted_second_moment - mean_weight.unsqueeze(-1) @ mean_weight.unsqueeze(-2)
    return 0.5 * torch.einsum("bi,bij,bj->b", epsilon.float(), fisher, epsilon.float())


def find_backbone(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "model"):
        return model.model
    base_prefix = getattr(model, "base_model_prefix", None)
    if base_prefix and hasattr(model, base_prefix):
        return getattr(model, base_prefix)
    raise RuntimeError("Could not locate the causal LM backbone.")


@torch.inference_mode()
def capture_final_hidden(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_length: int,
    max_hidden_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    backbone = find_backbone(model)
    hidden_rows: list[torch.Tensor] = []
    next_tokens: list[torch.Tensor] = []
    collected = 0

    for prompt in prompts:
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        output = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = output.last_hidden_state[0]
        valid_length = int(attention_mask[0].sum().item()) if attention_mask is not None else hidden.shape[0]
        usable = max(0, valid_length - 1)
        if usable == 0:
            continue
        remaining = max_hidden_tokens - collected
        take = min(usable, remaining)
        hidden_rows.append(hidden[:take].detach())
        next_tokens.append(input_ids[0, 1 : take + 1].detach())
        collected += take
        if collected >= max_hidden_tokens:
            break

    if not hidden_rows:
        raise RuntimeError("No hidden states were captured.")
    return torch.cat(hidden_rows, dim=0), torch.cat(next_tokens, dim=0)


@torch.inference_mode()
def lm_head_eigenspace(
    weight: torch.Tensor,
    max_rank: int,
    max_rows: int,
    centered: bool,
    gram_chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    vocabulary, hidden_dim = weight.shape
    used_rows = min(vocabulary, max_rows)
    if used_rows < vocabulary:
        indices = torch.linspace(0, vocabulary - 1, steps=used_rows, device=weight.device).round().long()
        selected = weight.index_select(0, indices)
    else:
        selected = weight

    mean = selected.float().mean(dim=0, keepdim=True) if centered else None
    gram = torch.zeros((hidden_dim, hidden_dim), device=weight.device, dtype=torch.float32)
    for start in range(0, used_rows, gram_chunk_rows):
        chunk = selected[start : start + gram_chunk_rows].float()
        if mean is not None:
            chunk = chunk - mean
        gram.addmm_(chunk.T, chunk)

    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0)
    basis = eigenvectors[:, order[:max_rank]]
    metadata = {
        "vocabulary_rows_total": vocabulary,
        "vocabulary_rows_used": used_rows,
        "row_subsampling": used_rows < vocabulary,
        "centered": centered,
    }
    return basis, eigenvalues, metadata


@torch.inference_mode()
def sample_eigenspace(
    samples: torch.Tensor,
    max_rank: int,
    center: bool,
    gram_chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = samples.float()
    if center:
        matrix = matrix - matrix.mean(dim=0, keepdim=True)
    if matrix.shape[0] == 1:
        vector = F.normalize(matrix[0], dim=0)
        return vector[:, None], matrix.square().sum().reshape(1)
    hidden_dim = matrix.shape[1]
    gram = torch.zeros((hidden_dim, hidden_dim), device=matrix.device, dtype=torch.float32)
    for start in range(0, matrix.shape[0], gram_chunk_rows):
        chunk = matrix[start : start + gram_chunk_rows]
        gram.addmm_(chunk.T, chunk)
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0)
    if eigenvalues.numel() and eigenvalues[0] > 0:
        eigenvalues[eigenvalues < eigenvalues[0] * 1e-7] = 0
    rank = min(max_rank, eigenvectors.shape[1])
    return eigenvectors[:, order[:rank]].contiguous(), eigenvalues


@torch.inference_mode()
def top_token_statistics(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    top_tokens: int,
    chunk_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    top_values: list[torch.Tensor] = []
    top_indices: list[torch.Tensor] = []
    for start in range(0, hidden.shape[0], chunk_tokens):
        chunk = hidden[start : start + chunk_tokens]
        logits = chunk @ weight.T
        values, indices = torch.topk(logits.float(), k=top_tokens, dim=-1)
        top_values.append(values)
        top_indices.append(indices)
    return torch.cat(top_values, dim=0), torch.cat(top_indices, dim=0)


@torch.inference_mode()
def fisher_and_margin_samples(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    top_tokens: int,
    fisher_samples_per_token: int,
    margin_competitors: int,
    chunk_tokens: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    generator = torch.Generator(device=hidden.device)
    generator.manual_seed(seed)
    fisher_rows: list[torch.Tensor] = []
    margin_rows: list[torch.Tensor] = []
    top1_top2_margins: list[torch.Tensor] = []
    competitor_count = min(margin_competitors, top_tokens - 1)

    for start in range(0, hidden.shape[0], chunk_tokens):
        hidden_chunk = hidden[start : start + chunk_tokens]
        logits = hidden_chunk @ weight.T
        top_values, top_indices = torch.topk(logits.float(), k=top_tokens, dim=-1)
        probabilities = torch.softmax(top_values, dim=-1)
        row_weights = weight[top_indices].float()
        mean_weight = (probabilities.unsqueeze(-1) * row_weights).sum(dim=1)

        chunk_fisher_rows: list[torch.Tensor] = []
        for _ in range(fisher_samples_per_token):
            sampled_position = torch.multinomial(
                probabilities,
                num_samples=1,
                replacement=True,
                generator=generator,
            )
            sampled_weight = row_weights.gather(
                1,
                sampled_position.unsqueeze(-1).expand(-1, -1, row_weights.shape[-1]),
            ).squeeze(1)
            chunk_fisher_rows.append(mean_weight - sampled_weight)
        fisher_rows.append(torch.stack(chunk_fisher_rows, dim=1).reshape(-1, hidden.shape[-1]))

        winner_weight = row_weights[:, :1, :]
        competitor_weight = row_weights[:, 1 : competitor_count + 1, :]
        margins = (top_values[:, :1] - top_values[:, 1 : competitor_count + 1]).clamp_min(1e-3)
        margin_rows.append(
            ((winner_weight - competitor_weight) / torch.sqrt(margins.unsqueeze(-1) + 0.1)).reshape(
                -1, hidden.shape[-1]
            )
        )
        top1_top2_margins.append(margins[:, 0])

    metadata = {
        "top_token_approximation": True,
        "estimator": "top-token Monte Carlo gradient samples",
        "top_tokens": top_tokens,
        "fisher_samples_per_token": fisher_samples_per_token,
        "margin_competitors": competitor_count,
        "top1_top2_margin": tensor_stats(torch.cat(top1_top2_margins)),
    }
    return torch.cat(fisher_rows, dim=0), torch.cat(margin_rows, dim=0), metadata


@torch.inference_mode()
def distribution_metrics(
    reference_hidden: torch.Tensor,
    candidate_hidden: torch.Tensor,
    weight: torch.Tensor,
    chunk_tokens: int,
) -> dict[str, float]:
    kl_values: list[torch.Tensor] = []
    flip_values: list[torch.Tensor] = []
    logit_mse_values: list[torch.Tensor] = []

    for start in range(0, reference_hidden.shape[0], chunk_tokens):
        ref = reference_hidden[start : start + chunk_tokens] @ weight.T
        cand = candidate_hidden[start : start + chunk_tokens] @ weight.T
        ref_float = ref.float()
        cand_float = cand.float()
        logp = F.log_softmax(ref_float, dim=-1)
        logq = F.log_softmax(cand_float, dim=-1)
        probabilities = logp.exp()
        kl_values.append((probabilities * (logp - logq)).sum(dim=-1))
        flip_values.append(ref_float.argmax(dim=-1).ne(cand_float.argmax(dim=-1)).float())
        logit_mse_values.append((ref_float - cand_float).square().mean(dim=-1))

    kl = torch.cat(kl_values)
    flips = torch.cat(flip_values)
    logit_mse = torch.cat(logit_mse_values)
    return {
        "kl_mean": float(kl.mean().item()),
        "kl_median": float(kl.median().item()),
        "kl_max": float(kl.max().item()),
        "token_flip_rate": float(flips.mean().item()),
        "logit_mse_mean": float(logit_mse.mean().item()),
    }


def normalize_rows_to(reference: torch.Tensor, perturbation: torch.Tensor, relative_norm: float) -> torch.Tensor:
    reference_norm = reference.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    perturbation_float = perturbation.float()
    perturbation_norm = perturbation_float.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scaled = perturbation_float / perturbation_norm * (relative_norm * reference_norm)
    return scaled.to(reference.dtype)


@torch.inference_mode()
def projection_and_perturbation_metrics(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bases: dict[str, torch.Tensor],
    rank_ratios: list[float],
    perturbation_rank_ratio: float,
    relative_norm: float,
    repeats: int,
    chunk_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hidden_dim = hidden.shape[-1]
    projection_results: list[dict[str, Any]] = []

    for method, basis in bases.items():
        for ratio in rank_ratios:
            rank = min(max(1, round(hidden_dim * ratio)), basis.shape[1])
            selected = basis[:, :rank].to(hidden.device)
            projected = (hidden.float() @ selected.float()) @ selected.float().T
            metrics = distribution_metrics(hidden, projected.to(hidden.dtype), weight, chunk_tokens)
            projection_results.append({"method": method, "rank": rank, "rank_ratio": ratio, **metrics})

    perturbation_results: list[dict[str, Any]] = []
    rank = max(1, round(hidden_dim * perturbation_rank_ratio))
    for method, basis in bases.items():
        selected = basis[:, : min(rank, basis.shape[1])].to(hidden.device).float()
        generator = torch.Generator(device=hidden.device)
        generator.manual_seed(seed)
        for repeat in range(repeats):
            raw = torch.randn(hidden.shape, generator=generator, device=hidden.device, dtype=torch.float32)
            inside = (raw @ selected) @ selected.T
            outside = raw - inside
            inside = normalize_rows_to(hidden, inside, relative_norm)
            outside = normalize_rows_to(hidden, outside, relative_norm)
            inside_metrics = distribution_metrics(hidden, hidden + inside, weight, chunk_tokens)
            outside_metrics = distribution_metrics(hidden, hidden + outside, weight, chunk_tokens)
            perturbation_results.append(
                {
                    "method": method,
                    "rank": selected.shape[1],
                    "rank_ratio": perturbation_rank_ratio,
                    "repeat": repeat,
                    "inside": inside_metrics,
                    "complement": outside_metrics,
                    "kl_sensitivity_ratio": inside_metrics["kl_mean"]
                    / max(outside_metrics["kl_mean"], 1e-12),
                }
            )
    return projection_results, perturbation_results


def write_summary(result: dict[str, Any], output_dir: Path) -> None:
    lines = [
        f"# {result['run']['name']}",
        "",
        f"- Evidence level: **{result['run']['evidence_level']}**",
        f"- Model: `{result['model']['id']}`",
        f"- Hidden tokens: {result['data']['hidden_tokens']}",
        f"- Hidden dimension: {result['data']['hidden_dim']}",
        "",
        "## Spectral concentration",
        "",
        "| Method | r90/d | r95/d | r99/d | Effective rank |",
        "|---|---:|---:|---:|---:|",
    ]
    hidden_dim = result["data"]["hidden_dim"]
    for method, metrics in result["spectra"].items():
        lines.append(
            f"| {method} | {metrics['r90'] / hidden_dim:.3f} | "
            f"{metrics['r95'] / hidden_dim:.3f} | {metrics['r99'] / hidden_dim:.3f} | "
            f"{metrics['effective_rank']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Split-half stability",
            "",
            "| Method | Projector overlap |",
            "|---|---:|",
        ]
    )
    for method, value in result["stability"].items():
        lines.append(f"| {method} | {value:.3f} |")

    lines.extend(
        [
            "",
            "## Equal-energy perturbation sensitivity",
            "",
            "| Method | Mean inside/complement KL ratio |",
            "|---|---:|",
        ]
    )
    by_method: dict[str, list[float]] = {}
    for row in result["perturbation_metrics"]:
        by_method.setdefault(row["method"], []).append(row["kl_sensitivity_ratio"])
    for method, values in by_method.items():
        lines.append(f"| {method} | {sum(values) / len(values):.3f} |")

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            f"- This is a small-model smoke test using `{result['data']['source']}` calibration.",
            "- The model-Fisher uses a top-token approximation.",
            "- LM-head rows may be subsampled.",
            "- No real W4 error is measured in this stage.",
            "- These results cannot support a paper claim or a final GO decision.",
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
        raise RuntimeError("CUDA was requested but is unavailable in this environment.")
    device = torch.device(device_name)
    dtype = resolve_dtype(config["model"]["dtype"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config["run"]["output_root"]) / f"{timestamp}_{config['run']['name']}"
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output_dir / "config.yaml")

    print(f"[1/7] Loading {config['model']['id']} from the local cache...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["id"],
        local_files_only=bool(config["model"]["local_files_only"]),
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["id"],
        local_files_only=bool(config["model"]["local_files_only"]),
        trust_remote_code=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    prompts = load_calibration_prompts(config["calibration"])
    print("[2/7] Capturing final normalized hidden states...", flush=True)
    hidden, next_tokens = capture_final_hidden(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_length=int(config["calibration"]["max_length"]),
        max_hidden_tokens=int(config["calibration"]["max_hidden_tokens"]),
        device=device,
    )
    weight = model.get_output_embeddings().weight.detach()
    hidden_dim = hidden.shape[-1]
    max_rank = max(max(1, round(hidden_dim * float(ratio))) for ratio in config["subspaces"]["rank_ratios"])
    gram_chunk_rows = int(config["subspaces"]["gram_chunk_rows"])

    print("[3/7] Computing LM-head and activation subspaces...", flush=True)
    lm_basis, lm_values, lm_metadata = lm_head_eigenspace(
        weight,
        max_rank=max_rank,
        max_rows=int(config["subspaces"]["lm_head_max_rows"]),
        centered=False,
        gram_chunk_rows=gram_chunk_rows,
    )
    centered_lm_basis, centered_lm_values, centered_lm_metadata = lm_head_eigenspace(
        weight,
        max_rank=max_rank,
        max_rows=int(config["subspaces"]["lm_head_max_rows"]),
        centered=True,
        gram_chunk_rows=gram_chunk_rows,
    )
    activation_basis, activation_values = sample_eigenspace(
        hidden, max_rank=max_rank, center=True, gram_chunk_rows=gram_chunk_rows
    )

    print("[4/7] Estimating top-token Fisher and margin subspaces...", flush=True)
    fisher_samples, margin_samples, fisher_metadata = fisher_and_margin_samples(
        hidden,
        weight,
        top_tokens=int(config["subspaces"]["fisher_top_tokens"]),
        fisher_samples_per_token=int(config["subspaces"]["fisher_samples_per_token"]),
        margin_competitors=int(config["subspaces"]["margin_competitors"]),
        chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
        seed=seed,
    )
    fisher_basis, fisher_values = sample_eigenspace(
        fisher_samples, max_rank=max_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )
    margin_basis, margin_values = sample_eigenspace(
        margin_samples, max_rank=max_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )

    random_matrix = torch.randn((hidden_dim, max_rank), device=device, dtype=torch.float32)
    random_basis, _ = torch.linalg.qr(random_matrix, mode="reduced")

    all_bases = {
        "lm_svd": lm_basis,
        "centered_lm_svd": centered_lm_basis,
        "activation_pca": activation_basis,
        "model_fisher": fisher_basis,
        "token_margin": margin_basis,
        "random": random_basis,
    }
    requested_methods = config["evaluation"]["methods"]
    bases = {method: all_bases[method] for method in requested_methods}

    print("[5/7] Measuring split-half stability...", flush=True)
    split = hidden.shape[0] // 2
    split_generator = torch.Generator(device=hidden.device)
    split_generator.manual_seed(seed + 700)
    permutation = torch.randperm(hidden.shape[0], generator=split_generator, device=hidden.device)
    hidden_a = hidden.index_select(0, permutation[:split])
    hidden_b = hidden.index_select(0, permutation[split:])
    requested_stability_rank = max(
        1,
        round(hidden_dim * float(config["subspaces"]["stability_rank_ratio"])),
    )
    stability_rank = min(requested_stability_rank, max_rank, hidden_a.shape[0] - 1, hidden_b.shape[0] - 1)
    activation_a, _ = sample_eigenspace(
        hidden_a, max_rank=stability_rank, center=True, gram_chunk_rows=gram_chunk_rows
    )
    activation_b, _ = sample_eigenspace(
        hidden_b, max_rank=stability_rank, center=True, gram_chunk_rows=gram_chunk_rows
    )

    fisher_samples_per_token = int(config["subspaces"]["fisher_samples_per_token"])
    margin_competitors = min(
        int(config["subspaces"]["margin_competitors"]),
        int(config["subspaces"]["fisher_top_tokens"]) - 1,
    )
    fisher_by_token = fisher_samples.reshape(hidden.shape[0], fisher_samples_per_token, hidden_dim)
    margin_by_token = margin_samples.reshape(hidden.shape[0], margin_competitors, hidden_dim)
    fisher_a = fisher_by_token.index_select(0, permutation[:split]).reshape(-1, hidden_dim)
    fisher_b = fisher_by_token.index_select(0, permutation[split:]).reshape(-1, hidden_dim)
    margin_a = margin_by_token.index_select(0, permutation[:split]).reshape(-1, hidden_dim)
    margin_b = margin_by_token.index_select(0, permutation[split:]).reshape(-1, hidden_dim)
    fisher_basis_a, _ = sample_eigenspace(
        fisher_a, max_rank=stability_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )
    fisher_basis_b, _ = sample_eigenspace(
        fisher_b, max_rank=stability_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )
    margin_basis_a, _ = sample_eigenspace(
        margin_a, max_rank=stability_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )
    margin_basis_b, _ = sample_eigenspace(
        margin_b, max_rank=stability_rank, center=False, gram_chunk_rows=gram_chunk_rows
    )
    stability = {
        "activation_pca": projector_overlap(activation_a[:, :stability_rank], activation_b[:, :stability_rank]),
        "model_fisher": projector_overlap(fisher_basis_a[:, :stability_rank], fisher_basis_b[:, :stability_rank]),
        "token_margin": projector_overlap(margin_basis_a[:, :stability_rank], margin_basis_b[:, :stability_rank]),
    }

    print("[6/7] Running exact full-vocabulary projection and perturbation metrics...", flush=True)
    eval_hidden = hidden[: int(config["calibration"]["eval_tokens"])]
    projection_metrics, perturbation_metrics = projection_and_perturbation_metrics(
        hidden=eval_hidden,
        weight=weight,
        bases=bases,
        rank_ratios=[float(value) for value in config["subspaces"]["rank_ratios"]],
        perturbation_rank_ratio=float(config["perturbation"]["rank_ratio"]),
        relative_norm=float(config["perturbation"]["relative_norm"]),
        repeats=int(config["perturbation"]["repeats"]),
        chunk_tokens=int(config["evaluation"]["logit_chunk_tokens"]),
        seed=seed + 100,
    )

    spectra = {
        "lm_svd": effective_rank_thresholds(lm_values),
        "centered_lm_svd": effective_rank_thresholds(centered_lm_values),
        "activation_pca": effective_rank_thresholds(activation_values),
        "model_fisher": effective_rank_thresholds(fisher_values),
        "token_margin": effective_rank_thresholds(margin_values),
    }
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
            "source": config["calibration"]["source"],
            "prompt_count": len(prompts),
            "hidden_tokens": hidden.shape[0],
            "eval_tokens": eval_hidden.shape[0],
            "hidden_dim": hidden_dim,
            "next_token_id_stats": tensor_stats(next_tokens.float()),
        },
        "approximations": {
            "lm_svd": lm_metadata,
            "centered_lm_svd": centered_lm_metadata,
            "model_fisher": fisher_metadata,
            "real_w4_error_measured": False,
        },
        "spectra": spectra,
        "stability": stability,
        "stability_protocol": {
            "requested_rank": requested_stability_rank,
            "effective_rank": stability_rank,
            "random_iid_split": True,
            "reused_per_token_fisher_margin_samples": True,
        },
        "projection_metrics": projection_metrics,
        "perturbation_metrics": perturbation_metrics,
        "bit_budget_sanity": {
            "8bit_12.5pct_plus_4bit_rest": average_bits(8, 4, 0.125),
            "8bit_20pct_plus_3bit_rest": average_bits(8, 3, 0.20),
        },
    }

    print("[7/7] Saving results...", flush=True)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    write_summary(result, output_dir)
    print(json.dumps({"status": "completed", "output_dir": str(output_dir)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
