"""Synthetic invariants for the impact-specific Student-t modification."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from oddrin_npe.simulation.multivariate import MultiImpactTailStudentTSimulator


class ImpactSpecificTailTests(unittest.TestCase):
    @staticmethod
    def simulator() -> MultiImpactTailStudentTSimulator:
        simulator = object.__new__(MultiImpactTailStudentTSimulator)
        simulator.dtype = torch.float32
        simulator.device = torch.device("cpu")
        simulator._grf_for = lambda _: SimpleNamespace(
            draw=lambda rows: torch.randn(rows, 5)
        )
        return simulator

    def test_error_draw_has_expected_shape_and_repeats_under_fixed_seed(self):
        rows = 32
        theta = torch.zeros(rows, 22)
        theta[:, 14] = 0.4
        theta[:, 19:22] = torch.tensor([4.0, 10.0, 25.0])
        scales = torch.full((rows, 3), 0.7)
        tau = torch.full((rows,), 0.8)
        simulator = self.simulator()

        torch.manual_seed(812)
        first = simulator._draw_errors_multi(0, theta, scales, tau)
        torch.manual_seed(812)
        repeated = simulator._draw_errors_multi(0, theta, scales, tau)

        self.assertEqual(first[0].shape, (rows, 3, 1))
        self.assertEqual(first[1].shape, (rows, 3, 5))
        torch.testing.assert_close(first[0], repeated[0], rtol=0, atol=0)
        torch.testing.assert_close(first[1], repeated[1], rtol=0, atol=0)

    def test_missing_tail_column_fails_closed(self):
        simulator = self.simulator()
        with self.assertRaisesRegex(ValueError, "must have 22 columns"):
            simulator._draw_errors_multi(
                0, torch.zeros(2, 21), torch.ones(2, 3), torch.ones(2),
            )

    def test_declared_tail_indices_control_the_three_marginal_scales(self):
        rows = 80_000
        theta = torch.zeros(rows, 22)
        theta[:, 19:22] = torch.tensor([4.0, 10.0, 25.0])
        simulator = self.simulator()
        simulator._grf_for = lambda _: SimpleNamespace(
            draw=lambda count: torch.zeros(count, 1)
        )
        torch.manual_seed(813)
        event_error, _ = simulator._draw_errors_multi(
            0, theta, torch.ones(rows, 3), torch.ones(rows),
        )
        marginal_sd = event_error[:, :, 0].std(0)
        self.assertGreater(float(marginal_sd[0]), float(marginal_sd[1]))
        self.assertGreater(float(marginal_sd[1]), float(marginal_sd[2]))


if __name__ == "__main__":
    unittest.main()
