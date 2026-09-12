import unittest

import torch

from oddrin_npe.core.data import Event
from oddrin_npe.modifications.nonlinear_mmi import (
    MIN_DERIVATIVE, MMI_THRESHOLD, NonlinearMMIStudentTSimulator,
    build_summary_design, fit_mmi_basis, nonlinear_summaries,
    truncated_gamma_log_prob,
)
from oddrin_npe.simulation.robust import StudentTSimulator


def _event(name, offset=0.0):
    n_cells = 8
    mmi = torch.tensor([
        [4.4, 5.0], [5.2, 5.8], [6.1, 6.6], [6.9, 7.3],
        [7.6, 8.0], [8.4, 8.9], [9.3, 9.8], [10.2, 10.8],
    ]) + offset
    return Event(
        event_id=1 if name == "a" else 2, name=name, flag="Train",
        pop=torch.tensor([10., 20., 30., 40., 50., 60., 70., 80.]),
        covs=torch.zeros(n_cells, 5), haz_mmi=mmi,
        night=torch.zeros(2), first_haz=torch.zeros(2),
        first_haz_night=torch.zeros(2), exposed_idx=torch.arange(n_cells),
        nrow=2, ncol=4, total_mort=float("nan"),
        poly_obs=torch.full((4,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3]),
                       torch.tensor([4, 5]), torch.tensor([6, 7])],
        poly_empty=torch.zeros(4, dtype=torch.bool))


def tiny_events():
    return [_event("a", 0.0), _event("b", -0.1)]


class Nonlinear19Tests(unittest.TestCase):
    def test_basis_is_outcome_blind_orthogonal_normalized_and_monotone(self):
        events = tiny_events()
        first = fit_mmi_basis(events)
        events[0].total_mort = 999.0
        events[0].poly_obs = torch.tensor([9., 8., 7., 6.])
        second = fit_mmi_basis(events)
        self.assertEqual(first.digest, second.digest)
        self.assertLess(abs(first.weighted_mean), 2e-10)
        self.assertLess(abs(first.weighted_mmi_covariance), 2e-9)
        grid = torch.linspace(MMI_THRESHOLD, 12.0, 10001,
                              dtype=torch.float64)
        self.assertAlmostEqual(float(first.value(grid).abs().max()), 1.0,
                               places=8)
        for gamma in (-first.gamma_max, 0.0, first.gamma_max):
            derivative = 1 + gamma * first.derivative(grid)
            self.assertGreaterEqual(float(derivative.min()),
                                    MIN_DERIVATIVE - 1e-8)

    def test_summary_design_uses_only_fixed_design(self):
        events = tiny_events()
        basis = fit_mmi_basis(events)
        first = build_summary_design(events, basis)
        events[1].total_mort = 123.0
        events[1].poly_obs[:] = 42.0
        second = build_summary_design(events, basis)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.n_events, 2)
        self.assertEqual(first.n_polygons, 8)
        self.assertTrue(first.nonempty_polygon.all())
        self.assertTrue(torch.isfinite(first.polygon_score).all())

    def test_gamma_zero_is_bit_exact_student_t_and_seed_repeatable(self):
        events = tiny_events()
        basis = fit_mmi_basis(events)
        theta = torch.tensor([
            [0.55, .3, 10.8, 1.2, 0., 0., 0., 0., 0., 0., 0., 0., 8., 0.],
            [0.70, .5, 11.0, 1.0, 0., 0., 0., 0., 0., 0., 0., 0., 15., 0.],
        ])
        nonlinear = NonlinearMMIStudentTSimulator(events, basis=basis)
        baseline = StudentTSimulator(events)
        first = nonlinear.simulate(theta, seed=1901, log_scale=False)
        reference = baseline.simulate(theta[:, :13], seed=1901,
                                      log_scale=False)
        second = nonlinear.simulate(theta, seed=1901, log_scale=False)
        self.assertTrue(torch.equal(first["total"], reference["total"]))
        self.assertTrue(torch.equal(first["poly"], reference["poly"]))
        self.assertTrue(torch.equal(first["total"], second["total"]))
        self.assertTrue(torch.equal(first["poly"], second["poly"]))

    def test_gamma_bounds_fail_closed_and_prior_support_is_finite(self):
        events = tiny_events()
        basis = fit_mmi_basis(events)
        simulator = NonlinearMMIStudentTSimulator(events, basis=basis)
        theta = torch.tensor([[.55, .3, 10.8, 1.2] + [0.] * 8
                              + [8., basis.gamma_max + .01]])
        with self.assertRaises(ValueError):
            simulator.simulate(theta, seed=1902, log_scale=False)
        values = torch.tensor([0.0, basis.gamma_max, basis.gamma_max + .01])
        logp = truncated_gamma_log_prob(values, basis)
        self.assertTrue(torch.isfinite(logp[:2]).all())
        self.assertTrue(torch.isneginf(logp[-1]))

    def test_recovery_summaries_are_finite_on_raw_counts(self):
        events = tiny_events()
        basis = fit_mmi_basis(events)
        design = build_summary_design(events, basis)
        total = torch.tensor([[0., 2.], [8., 1.], [30., 20.]])
        polygon = torch.tensor([
            [0., 0., 0., 0., 1., 0., 1., 0.],
            [0., 1., 2., 5., 0., 0., 0., 1.],
            [2., 5., 9., 14., 1., 4., 6., 9.],
        ])
        summary, names = nonlinear_summaries(total, polygon, design)
        self.assertEqual(summary.shape, (3, len(names)))
        self.assertGreater(len(names), 20)
        self.assertTrue(torch.isfinite(summary).all())


if __name__ == "__main__":
    unittest.main()
