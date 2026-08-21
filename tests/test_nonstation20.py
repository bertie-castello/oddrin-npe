import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

from npe_oddrin.data import Event
from npe_oddrin.nonstation20 import (
    ETA_MAX, ETA_MIN, NonstationaryMMIPrior,
    NonstationaryMMIStudentTSimulator, build_nonstationary_design,
    local_variance_multiplier,
)
from npe_oddrin.robust_sim import StudentTSimulator


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/phase20_nonstationary_screen.py"
SPEC = importlib.util.spec_from_file_location("phase20_nonstationary_screen", SCRIPT)
SCREEN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SCREEN)


def _event(name="event", polygons=([0], [1], [2], [3])):
    n_cells = 4
    return Event(
        event_id=1, name=name, flag="Train",
        pop=torch.tensor([100.0, 200.0, 300.0, 400.0]),
        covs=torch.zeros(n_cells, 5),
        haz_mmi=torch.tensor([[4.4], [5.5], [7.0], [8.5]]),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(n_cells),
        nrow=1, ncol=n_cells, total_mort=float("nan"),
        poly_obs=torch.full((len(polygons),), torch.nan),
        poly_cell_idx=[torch.tensor(value, dtype=torch.long)
                       for value in polygons],
        poly_empty=torch.tensor([not len(value) for value in polygons]))


def _theta(rows=8):
    value = torch.zeros(rows, 13)
    value[:, 0] = .6
    value[:, 1] = 1.0
    value[:, 2] = 10.0
    value[:, 3] = 1.2
    value[:, 12] = 8.0
    return value


class Nonstationary20Tests(unittest.TestCase):
    def test_design_is_outcome_blind_aligned_and_weight_standardised(self):
        event = _event()
        first = build_nonstationary_design([event])
        event.total_mort = 999.0
        event.poly_obs = torch.arange(4.0)
        second = build_nonstationary_design([event])
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.n_events, 1)
        self.assertEqual(first.n_polygons, 4)
        self.assertEqual(first.polygon_event_index.tolist(), [0, 0, 0, 0])
        z, weight = first.cell_covariate[0], first.cell_weight[0]
        self.assertAlmostEqual(float((weight * z).sum()), 0.0, places=12)
        self.assertAlmostEqual(float((weight * z.square()).sum()), 1.0,
                               places=12)

    def test_multiplier_has_exact_null_unit_rms_and_direction(self):
        design = build_nonstationary_design([_event()])
        z, weight = design.cell_covariate[0], design.cell_weight[0]
        eta = torch.tensor([0.0, -.4, .4], dtype=torch.float64)
        amplitude = local_variance_multiplier(eta, z, weight)
        self.assertTrue(torch.equal(amplitude[0], torch.ones_like(z)))
        rms = (amplitude.square() * weight[None, :]).sum(1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-12))
        low, high = int(z.argmin()), int(z.argmax())
        self.assertLess(float(amplitude[-1, low]), float(amplitude[-1, high]))
        self.assertGreater(float(amplitude[1, low]), float(amplitude[1, high]))

    def test_eta_zero_is_bit_exact_student_t_and_seed_repeatable(self):
        events = [_event()]
        base = StudentTSimulator(events, device="cpu")
        candidate = NonstationaryMMIStudentTSimulator(events, device="cpu")
        theta = _theta()
        expected = base.simulate(theta, subset="Train", seed=77,
                                 log_scale=False)
        augmented = torch.cat((theta, torch.zeros(len(theta), 1)), 1)
        actual = candidate.simulate(augmented, subset="Train", seed=77,
                                    log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))
        repeat = candidate.simulate(augmented, subset="Train", seed=77,
                                    log_scale=False)
        self.assertTrue(torch.equal(actual["total"], repeat["total"]))
        self.assertTrue(torch.equal(actual["poly"], repeat["poly"]))

    def test_common_cell_projection_conserves_partition(self):
        # Singleton polygons are a true partition of the common cell field.
        events = [_event()]
        simulator = NonstationaryMMIStudentTSimulator(events, device="cpu")
        theta = torch.cat((_theta(32), torch.full((32, 1), .4)), 1)
        result = simulator.simulate(theta, subset="Train", seed=91,
                                    log_scale=False)
        self.assertTrue(torch.equal(result["total"][:, 0],
                                    result["poly"].sum(1)))

    def test_prior_bounds_and_density(self):
        torch.manual_seed(8)
        prior = NonstationaryMMIPrior()
        sample = prior.sample(128)
        self.assertEqual(sample.shape, (128, 14))
        self.assertTrue(bool((sample[:, 13] >= ETA_MIN).all()))
        self.assertTrue(bool((sample[:, 13] <= ETA_MAX).all()))
        self.assertTrue(bool(prior.within_support(sample).all()))
        self.assertTrue(bool(torch.isfinite(prior.log_prob(sample)).all()))
        bad = sample[:1].clone()
        bad[:, 13] = ETA_MAX + .01
        self.assertFalse(bool(prior.within_support(bad).item()))
        self.assertTrue(bool(torch.isneginf(prior.log_prob(bad)).item()))

    def test_summaries_are_finite_and_aligned(self):
        events = [_event()]
        design = build_nonstationary_design(events)
        total = torch.tensor([[0.0], [10.0], [3.0], [5.0]])
        polygon = torch.tensor([[0., 0., 0., 0.], [1., 2., 3., 4.],
                                [0., 1., 2., 0.], [5., 0., 0., 0.]])
        summary, names = SCREEN.nonstationary_summaries(total, polygon, design)
        self.assertEqual(summary.shape, (4, len(names)))
        self.assertTrue(np.isfinite(summary).all())
        self.assertIn("hetero_residual_variance_slope_mean", names)

    def test_same_law_discrepancy_and_planted_high_mmi_variance(self):
        design = build_nonstationary_design([_event()])
        generator = np.random.default_rng(20)
        predictive = generator.normal(size=(500, 4))
        # A typical same-law pseudo-observation is not forced to either tail.
        ordinary = SCREEN.predictive_variance_slope_discrepancy(
            predictive[0], predictive[1:], design, variance_floor=.01)
        self.assertGreater(ordinary["expected_randomized_quantile"], .001)
        self.assertLess(ordinary["expected_randomized_quantile"], .999)
        # Concentrate a large residual in the polygon with highest MMI score.
        planted = np.zeros(4)
        planted[int(design.polygon_score.argmax())] = 12.0
        result = SCREEN.predictive_variance_slope_discrepancy(
            planted, predictive, design, variance_floor=.01)
        self.assertGreater(result["expected_randomized_quantile"], .99)
        self.assertTrue(result["tail_extreme_1_to_99"])


if __name__ == "__main__":
    unittest.main()
