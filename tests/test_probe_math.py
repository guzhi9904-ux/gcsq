from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from run_subspace_probe import (  # noqa: E402
    average_bits,
    fisher_and_margin_samples,
    projector_overlap,
    sample_eigenspace,
    softmax_kl_quadratic,
)
from run_rtn_boundary_probe import (  # noqa: E402
    binary_auprc,
    binary_auroc,
    error_risk_metrics,
    resolve_layer_indices,
    rtn_quantize_weight,
    spearman_correlation,
    temporarily_quantized_block,
)
from run_candidate_selection import (  # noqa: E402
    add_joint_scores,
    analyze_layer_candidates,
    select_candidate,
    upper_tail_mean,
    validate_disjoint_data_configs,
    wilson_interval,
)
from run_trajectory_relevance import (  # noqa: E402
    apply_trajectory_gate,
    paired_bootstrap_mean_difference,
    summarize_trajectories,
    trajectory_pair_metrics,
    trim_at_eos,
)


class ProbeMathTests(unittest.TestCase):
    def test_average_bit_budget(self) -> None:
        self.assertAlmostEqual(average_bits(8, 4, 0.125), 4.5)
        self.assertAlmostEqual(average_bits(8, 3, 0.20), 4.0)
        with self.assertRaises(ValueError):
            average_bits(8, 4, 1.2)

    def test_projector_overlap(self) -> None:
        torch.manual_seed(0)
        basis, _ = torch.linalg.qr(torch.randn(12, 4), mode="reduced")
        self.assertAlmostEqual(projector_overlap(basis, basis), 1.0, places=5)
        orthogonal = torch.eye(12)[:, 4:8]
        coordinate = torch.eye(12)[:, :4]
        self.assertAlmostEqual(projector_overlap(coordinate, orthogonal), 0.0, places=6)

    def test_softmax_kl_quadratic_matches_small_perturbation(self) -> None:
        torch.manual_seed(4)
        weight = torch.randn(11, 5, dtype=torch.float64)
        hidden = torch.randn(3, 5, dtype=torch.float64)
        epsilon = 1e-4 * torch.randn(3, 5, dtype=torch.float64)

        logp = F.log_softmax(hidden @ weight.T, dim=-1)
        logq = F.log_softmax((hidden + epsilon) @ weight.T, dim=-1)
        exact = (logp.exp() * (logp - logq)).sum(dim=-1)
        quadratic = softmax_kl_quadratic(weight, hidden, epsilon).double()

        torch.testing.assert_close(exact, quadratic, rtol=5e-3, atol=1e-10)

    def test_chunked_gram_eigenspace_matches_svd(self) -> None:
        torch.manual_seed(8)
        samples = torch.randn(64, 12)
        centered = samples - samples.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        expected = vh[:4].T
        actual, _ = sample_eigenspace(samples, max_rank=4, center=True, gram_chunk_rows=7)
        self.assertGreater(projector_overlap(expected, actual), 0.999)

    def test_streamed_fisher_margin_shapes(self) -> None:
        torch.manual_seed(9)
        hidden = torch.randn(7, 5)
        weight = torch.randn(13, 5)
        fisher, margin, metadata = fisher_and_margin_samples(
            hidden,
            weight,
            top_tokens=4,
            fisher_samples_per_token=2,
            margin_competitors=2,
            chunk_tokens=3,
            seed=11,
        )
        self.assertEqual(fisher.shape, (14, 5))
        self.assertEqual(margin.shape, (14, 5))
        self.assertEqual(metadata["margin_competitors"], 2)

    def test_groupwise_rtn_quantization(self) -> None:
        weight = torch.tensor(
            [[-1.0, -0.4, 0.0, 0.6, 1.0], [0.0, 0.0, 0.0, -2.0, 2.0]]
        )
        quantized, report = rtn_quantize_weight(weight, bits=4, group_size=3)
        self.assertEqual(quantized.shape, weight.shape)
        self.assertEqual(report["qmin"], -8)
        self.assertEqual(report["qmax"], 7)
        self.assertEqual(report["groups"], 4)
        self.assertTrue(torch.isfinite(quantized).all())
        self.assertLess(report["weight_mse"], 0.02)

        clipped, clipped_report = rtn_quantize_weight(
            weight,
            bits=4,
            group_size=3,
            clip_ratio=0.5,
        )
        self.assertEqual(clipped_report["clip_ratio"], 0.5)
        self.assertLessEqual(float(clipped[0, :3].abs().max()), 0.5 + 1e-6)
        with self.assertRaises(ValueError):
            rtn_quantize_weight(weight, bits=4, group_size=3, clip_ratio=0)

    def test_temporary_quantization_restores_weights(self) -> None:
        torch.manual_seed(13)
        block = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.ReLU(), torch.nn.Linear(5, 4))
        linears = [module for module in block if isinstance(module, torch.nn.Linear)]
        originals = [module.weight.detach().clone() for module in linears]
        with temporarily_quantized_block(block, bits=4, group_size=3, module_name_filters=[]) as report:
            self.assertEqual(report["module_count"], 2)
            self.assertTrue(
                any(not torch.equal(module.weight, original) for module, original in zip(linears, originals))
            )
        for module, original in zip(linears, originals):
            torch.testing.assert_close(module.weight, original, rtol=0, atol=0)

    def test_ranking_metrics(self) -> None:
        scores = torch.tensor([0.1, 0.4, 0.2, 0.3])
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.bool)
        self.assertAlmostEqual(spearman_correlation(scores, scores), 1.0)
        self.assertAlmostEqual(binary_auroc(scores, labels), 1.0)
        self.assertAlmostEqual(binary_auprc(scores, labels), 1.0)

    def test_boundary_metric_detects_margin_crossing(self) -> None:
        weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        reference = torch.tensor([[1.0, 0.0], [0.8, 0.0]])
        candidate = torch.tensor([[0.0, 1.2], [0.7, 0.1]])
        coordinate_basis = torch.eye(2)
        metrics, rows = error_risk_metrics(
            reference,
            candidate,
            weight,
            coordinate_basis,
            coordinate_basis,
            torch.ones(2),
            top_k=3,
            margin_tau=1e-4,
            chunk_tokens=1,
        )
        self.assertEqual(metrics["token_count"], 2)
        self.assertEqual(rows["flip"], [True, False])
        self.assertTrue(rows["boundary_crossing_topk"][0])
        self.assertFalse(rows["boundary_crossing_topk"][1])

    def test_one_sided_boundary_ignores_safe_direction(self) -> None:
        weight = torch.eye(2)
        reference = torch.tensor([[1.0, 0.0], [0.8, 0.0]])
        safer = torch.tensor([[1.2, -0.1], [1.0, -0.1]])
        basis = torch.eye(2)
        _, rows = error_risk_metrics(
            reference,
            safer,
            weight,
            basis,
            basis,
            torch.ones(2),
            top_k=2,
            margin_tau=1e-4,
            chunk_tokens=1,
        )
        self.assertEqual(rows["topk_positive_squared"], [0.0, 0.0])

    def test_candidate_selection_helpers(self) -> None:
        self.assertAlmostEqual(upper_tail_mean([1.0, 2.0, 3.0, 4.0], 0.5), 3.5)
        low, high = wilson_interval(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        candidates = [
            {
                "clip_ratio": 0.8,
                "calibration_scores": {
                    "weight_mse": 2.0,
                    "local_fisher": 1.0,
                    "boundary_cvar": 3.0,
                },
            },
            {
                "clip_ratio": 1.0,
                "calibration_scores": {
                    "weight_mse": 1.0,
                    "local_fisher": 3.0,
                    "boundary_cvar": 1.0,
                },
            },
        ]
        add_joint_scores(candidates, fisher_weight=1.0, boundary_weight=2.0)
        self.assertEqual(select_candidate(candidates, "weight_mse")["clip_ratio"], 1.0)
        self.assertEqual(
            select_candidate(candidates, "joint_fisher_boundary")["clip_ratio"],
            1.0,
        )
        validate_disjoint_data_configs(
            {
                "source": "text_file",
                "path": "same.txt",
                "chunk_chars": 100,
                "skip_prompts": 0,
                "max_prompts": 4,
            },
            {
                "source": "text_file",
                "path": "same.txt",
                "chunk_chars": 100,
                "skip_prompts": 4,
                "max_prompts": 4,
            },
        )
        with self.assertRaises(ValueError):
            validate_disjoint_data_configs(
                {
                    "source": "text_file",
                    "path": "same.txt",
                    "chunk_chars": 100,
                    "skip_prompts": 0,
                    "max_prompts": 4,
                },
                {
                    "source": "text_file",
                    "path": "same.txt",
                    "chunk_chars": 100,
                    "skip_prompts": 3,
                    "max_prompts": 4,
                },
            )

    def test_candidate_actionability_gate(self) -> None:
        def row(
            ratio: float,
            weight: float,
            hidden: float,
            fisher: float,
            boundary: float,
            joint: float,
            flip: float,
            kl: float,
        ) -> dict:
            return {
                "clip_ratio": ratio,
                "calibration_scores": {
                    "weight_mse": weight,
                    "hidden_mse": hidden,
                    "logit_mse": hidden,
                    "global_fisher": fisher,
                    "local_fisher": fisher,
                    "boundary_mean": boundary,
                    "boundary_cvar": boundary,
                    "joint_fisher_boundary": joint,
                },
                "test": {"token_flip_rate": flip, "kl_mean": kl},
            }

        candidates = [
            row(0.8, 3.0, 3.0, 3.0, 1.0, 0.0, 0.05, 0.99),
            row(0.9, 2.0, 1.0, 2.0, 2.0, 1.0, 0.08, 0.98),
            row(1.0, 1.0, 2.0, 1.0, 3.0, 2.0, 0.10, 1.00),
        ]
        analysis = analyze_layer_candidates(
            layer_index=3,
            candidates=candidates,
            baseline_clip_ratio=1.0,
            primary_selector="joint_fisher_boundary",
            comparator_selectors=["hidden_mse", "local_fisher"],
            gate_config={
                "minimum_relative_flip_reduction": 0.15,
                "maximum_relative_kl_increase": 0.02,
            },
        )
        self.assertTrue(analysis["gate"]["passed"])
        self.assertEqual(analysis["gate"]["primary_selected_clip_ratio"], 0.8)

    def test_trajectory_metrics_and_eos_trimming(self) -> None:
        self.assertEqual(trim_at_eos([1, 2, 9, 9], {9}), [1, 2, 9])
        thresholds = [1, 2, 4]
        exact = trajectory_pair_metrics([1, 2, 9], [1, 2, 9], 4, thresholds)
        diverged = trajectory_pair_metrics([1, 2, 3, 4], [1, 2, 8, 4], 4, thresholds)
        self.assertEqual(exact["survival_length"], 4)
        self.assertFalse(exact["divergence_observed"])
        self.assertEqual(diverged["first_divergence_position"], 2)
        self.assertEqual(diverged["survival_length"], 2)
        summary = summarize_trajectories([exact, diverged], thresholds)
        self.assertEqual(summary["mean_survival_length"], 3.0)
        self.assertEqual(summary["prefix_survival_rate"]["4"], 0.5)

    def test_paired_trajectory_bootstrap_and_gate(self) -> None:
        bootstrap = paired_bootstrap_mean_difference(
            primary=[8.0, 8.0, 8.0, 8.0],
            baseline=[4.0, 4.0, 4.0, 4.0],
            repeats=100,
            seed=5,
        )
        self.assertEqual(bootstrap["mean_difference"], 4.0)
        self.assertEqual(bootstrap["ci95_low"], 4.0)
        comparison_rtn = {
            "mean_survival_relative_improvement": 0.5,
            "survival_length_paired_bootstrap": {"ci95_low": 2.0},
            "prefix_survival_rate_gain": 0.2,
        }
        comparison_fisher = {
            "mean_survival_relative_improvement": 0.1,
            "survival_length_paired_bootstrap": {"ci95_low": 0.5},
            "prefix_survival_rate_gain": 0.1,
        }
        gate = apply_trajectory_gate(
            comparison_rtn,
            comparison_fisher,
            {
                "minimum_mean_survival_relative_improvement_vs_rtn": 0.2,
                "minimum_prefix_rate_gain_vs_rtn": 0.05,
                "require_positive_bootstrap_ci_vs_rtn": True,
                "minimum_mean_survival_relative_improvement_vs_fisher": 0.05,
                "require_positive_bootstrap_ci_vs_fisher": True,
            },
        )
        self.assertEqual(gate["decision"], "GO")

    def test_layer_index_resolution(self) -> None:
        self.assertEqual(resolve_layer_indices([0, 2, -1], 4), [0, 2, 3])
        with self.assertRaises(ValueError):
            resolve_layer_indices([4], 4)


if __name__ == "__main__":
    unittest.main()
