"""Scientific error-law checks independent of real earthquake outcomes."""
import unittest

import torch

from oddrin_npe.simulation.local_student_t import LocalStudentTSimulator
from oddrin_npe.simulation.mortality import MortalitySimulator


class TwoCellField:
    def draw(self, n):
        z = torch.randn(n, 2, dtype=torch.float64)
        z[:, 1] = .6 * z[:, 0] + .8 * z[:, 1]
        return z


def simulator():
    sim = LocalStudentTSimulator([], dtype=torch.float64, device="cpu")
    sim._grf_for = lambda i: TwoCellField()
    return sim


class LocalStudentTTests(unittest.TestCase):
    def test_variance_covariance_and_gaussian_event_tail(self):
        torch.manual_seed(555)
        n = 300_000
        theta = torch.zeros(n, 13, dtype=torch.float64)
        theta[:, 12] = 8
        sigma = torch.ones(n, dtype=torch.float64)
        tau = torch.full_like(sigma, 1.5)
        event, local = simulator()._draw_errors(0, theta, sigma, tau)
        self.assertAlmostEqual(event.var().item(), 1., delta=.015)
        self.assertAlmostEqual((event**4).mean().item(), 3., delta=.12)
        self.assertAlmostEqual(local[:, 0].var().item(), 3., delta=.09)
        self.assertAlmostEqual(torch.corrcoef(local.T)[0, 1].item(), .6, delta=.015)
        self.assertLess(abs(torch.corrcoef(torch.stack((event[:, 0]**2,
                                                       local[:, 0]**2)))[0, 1]), .015)
        self.assertGreater((local[:, 0].abs() > 4.5).double().mean(), .015)

    def test_gaussian_limit_is_exact(self):
        theta = torch.ones(100, 13, dtype=torch.float64)
        theta[:, 12] = torch.inf
        s = torch.ones(100, dtype=torch.float64)
        sim = simulator()
        torch.manual_seed(99)
        actual = sim._draw_errors(0, theta, s, s)
        torch.manual_seed(99)
        expected = MortalitySimulator._draw_errors(sim, 0, theta, s, s)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))

    def test_zero_tau_and_replay(self):
        theta = torch.ones(100, 13, dtype=torch.float64)
        theta[:, 12] = 5
        s = torch.ones(100, dtype=torch.float64)
        torch.manual_seed(84)
        first = simulator()._draw_errors(0, theta, s, s * 0)
        torch.manual_seed(84)
        second = simulator()._draw_errors(0, theta, s, s * 0)
        self.assertEqual(torch.count_nonzero(first[1]), 0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))


if __name__ == "__main__":
    unittest.main()
