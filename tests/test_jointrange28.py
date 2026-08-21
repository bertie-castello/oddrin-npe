"""Synthetic-only Phase28 tests; no project outcome artifact is loaded."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

from npe_oddrin.data import Event, ImpactObs, IMPACT_TYPES, MultiImpact
from npe_oddrin.jointrange28 import (
    W_INDEX, JointRangeMultiTPrior, JointRangeMultiTSimulator)
from npe_oddrin.multisim import MultiStudentTSimulator


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/phase28_joint_range_screen.py"
SPEC = importlib.util.spec_from_file_location("phase28_joint_range_screen", SCRIPT)
SCREEN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SCREEN)


def tiny_design():
    event = Event(
        event_id=1, name="tiny", flag="Train",
        pop=torch.tensor([100., 120., 90., 110., 130.]),
        covs=torch.zeros(5, 5), haz_mmi=torch.full((5, 2), 7.),
        night=torch.zeros(2), first_haz=torch.zeros(2),
        first_haz_night=torch.zeros(2),
        exposed_idx=torch.tensor([0, 6, 12, 18, 24]),
        nrow=1, ncol=25, total_mort=float("nan"),
        poly_obs=torch.full((3,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2]),
                       torch.tensor([3, 4])],
        poly_empty=torch.tensor([False, False, False]))
    observations = []
    for impact in IMPACT_TYPES:
        observations.extend([
            ImpactObs(impact, "a", float("nan"), None, False, None,
                      torch.tensor([0, 1])),
            ImpactObs(impact, "b", float("nan"), None, False, None,
                      torch.tensor([2])),
            ImpactObs(impact, "c", float("nan"), None, False, None,
                      torch.tensor([3, 4])),
        ])
    multi = MultiImpact(
        event_id=1, name="tiny", flag="Train", n_cells=5, aligned=True,
        has_buildings=True, obs=observations,
        n_buildings=torch.tensor([30., 40., 20., 35., 45.]))
    return event, multi


class JointRange28Tests(unittest.TestCase):
    def test_prior_support_and_boundary(self):
        torch.manual_seed(28)
        prior = JointRangeMultiTPrior()
        theta = prior.sample(20_000)
        self.assertEqual(theta.shape, (20_000, 21))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertAlmostEqual(theta[:, W_INDEX].mean().item(), .2, delta=.01)
        boundary = theta[:1].clone()
        boundary[:, W_INDEX] = 0
        self.assertTrue(torch.isfinite(prior.log_prob(boundary)).all())
        boundary[:, W_INDEX] = 1
        self.assertTrue(torch.isneginf(prior.log_prob(boundary)).all())

    def test_w_zero_is_bit_exact_joint_student_t(self):
        event, multi = tiny_design()
        theta = JointRangeMultiTPrior().sample(11)
        theta[:, W_INDEX] = 0
        base = MultiStudentTSimulator([event], [multi])
        candidate = JointRangeMultiTSimulator([event], [multi])
        expected = base.simulate(theta[:, :W_INDEX], subset="All", seed=2801,
                                 log_scale=False)
        actual = candidate.simulate(theta, subset="All", seed=2801,
                                    log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_mix_is_variance_preserving_at_boundaries(self):
        torch.manual_seed(2802)
        long = torch.randn(30_000, 3, 2)
        short = torch.randn(30_000, 3, 2)
        zero = JointRangeMultiTSimulator.mix_fields(
            torch.zeros(len(long)), long, short)
        one = JointRangeMultiTSimulator.mix_fields(
            torch.ones(len(long)), long, short)
        half = JointRangeMultiTSimulator.mix_fields(
            torch.full((len(long),), .5), long, short)
        self.assertTrue(torch.equal(zero, long))
        self.assertTrue(torch.equal(one, short))
        self.assertAlmostEqual(float(half.var()), 1.0, delta=.025)

    def test_short_component_changes_range_but_preserves_cross_impact(self):
        event, multi = tiny_design()
        simulator = JointRangeMultiTSimulator([event], [multi])
        theta = JointRangeMultiTPrior().sample(12_000)
        theta[:, 0] = theta[:, 12] = theta[:, 13] = .7
        theta[:, 1] = 1
        theta[:, 14] = .6
        theta[:, 19] = 200
        theta[:, W_INDEX] = 1
        simulator._joint_range_outer_seed = 2803
        torch.manual_seed(2803)
        _, field = simulator._draw_errors_multi(
            0, theta, theta[:, [0, 12, 13]], theta[:, 1])
        # Cells 0 and 2 are 0.5 degrees apart in this synthetic design.
        spatial = float(torch.corrcoef(field[:, 0, [0, 2]].T)[0, 1])
        cross_impact = float(torch.corrcoef(field[:, :2, 0].T)[0, 1])
        self.assertLess(spatial, .15)
        self.assertAlmostEqual(cross_impact, .6, delta=.06)

    def test_explicit_seed_repeats_and_private_stream_does_not_advance_base(self):
        event, multi = tiny_design()
        theta = JointRangeMultiTPrior().sample(7)
        theta[:, W_INDEX] = .5
        simulator = JointRangeMultiTSimulator([event], [multi])
        first = simulator.simulate(theta, subset="All", seed=2804,
                                   log_scale=False)
        again = simulator.simulate(theta, subset="All", seed=2804,
                                   log_scale=False)
        self.assertTrue(torch.equal(first["total"], again["total"]))
        self.assertTrue(torch.equal(first["poly"], again["poly"]))

        torch.manual_seed(2805)
        before = torch.random.get_rng_state().clone()
        simulator._joint_range_outer_seed = 2805
        simulator._short_field(0, 4)
        after = torch.random.get_rng_state()
        self.assertTrue(torch.equal(before, after))

    def test_pair_thinning_is_deterministic_and_unique(self):
        left = torch.arange(2_000)
        right = left + 5
        a, b = SCREEN._thin_pairs(left, right, maximum=256)
        c, d = SCREEN._thin_pairs(left, right, maximum=256)
        self.assertEqual(len(a), 256)
        self.assertEqual(len(torch.unique(a)), 256)
        self.assertTrue(torch.equal(a, c))
        self.assertTrue(torch.equal(b, d))


if __name__ == "__main__":
    unittest.main()
