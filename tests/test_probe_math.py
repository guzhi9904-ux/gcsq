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


if __name__ == "__main__":
    unittest.main()
