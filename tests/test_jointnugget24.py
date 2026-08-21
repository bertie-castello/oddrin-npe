"""Synthetic-only Phase24 tests; no project outcome artifact is loaded."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import torch

from npe_oddrin.data import Event, ImpactObs, IMPACT_TYPES, MultiImpact
from npe_oddrin.jointnugget24 import (
    ETA_INDEX, JointNuggetMultiTPrior, JointNuggetMultiTSimulator)
from npe_oddrin.multisim import MultiStudentTSimulator


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/phase24_joint_nugget_screen.py"
SPEC = importlib.util.spec_from_file_location("phase24_joint_nugget_screen", SCRIPT)
SCREEN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SCREEN)


def tiny_design():
    event = Event(
        event_id=1, name="tiny", flag="Train",
        pop=torch.tensor([100., 120., 90., 110.]),
        covs=torch.zeros(4, 5), haz_mmi=torch.full((4, 2), 7.),
        night=torch.zeros(2), first_haz=torch.zeros(2),
        first_haz_night=torch.zeros(2), exposed_idx=torch.arange(4),
        nrow=2, ncol=2, total_mort=float("nan"),
        poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.tensor([False, False]))
    observations = []
    for impact in IMPACT_TYPES:
        observations.extend([
            ImpactObs(impact, "a", float("nan"), None, False, None,
                      torch.tensor([0, 1])),
            ImpactObs(impact, "b", float("nan"), None, False, None,
                      torch.tensor([2, 3])),
        ])
    multi = MultiImpact(
        event_id=1, name="tiny", flag="Train", n_cells=4, aligned=True,
        has_buildings=True, obs=observations,
        n_buildings=torch.tensor([30., 40., 20., 35.]))
    return event, multi


class JointNugget24Tests(unittest.TestCase):
    def test_prior_support_and_boundary(self):
        torch.manual_seed(24)
        prior = JointNuggetMultiTPrior()
        theta = prior.sample(20_000)
        self.assertEqual(theta.shape, (20_000, 21))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertAlmostEqual(theta[:, ETA_INDEX].mean().item(), .2, delta=.01)
        boundary = theta[:1].clone()
        boundary[:, ETA_INDEX] = 0
        self.assertTrue(torch.isfinite(prior.log_prob(boundary)).all())
        boundary[:, ETA_INDEX] = 1
        self.assertTrue(torch.isneginf(prior.log_prob(boundary)).all())

    def test_eta_zero_is_bit_exact_joint_student_t(self):
        event, multi = tiny_design()
        theta = JointNuggetMultiTPrior().sample(11)
        theta[:, ETA_INDEX] = 0
        base = MultiStudentTSimulator([event], [multi])
        candidate = JointNuggetMultiTSimulator([event], [multi])
        expected = base.simulate(theta[:, :ETA_INDEX], subset="All", seed=2401,
                                 log_scale=False)
        actual = candidate.simulate(theta, subset="All", seed=2401,
                                    log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_eta_one_preserves_cross_impact_but_removes_cell_correlation(self):
        event, multi = tiny_design()
        theta = JointNuggetMultiTPrior().sample(12_000)
        theta[:, 0] = theta[:, 12] = theta[:, 13] = .7
        theta[:, 1] = 1
        theta[:, 14] = .6
        theta[:, 19] = 30
        theta[:, ETA_INDEX] = 1
        simulator = JointNuggetMultiTSimulator([event], [multi])
        simulator._joint_nugget_outer_seed = 2402
        simulator._joint_nugget_generators = {}
        torch.manual_seed(2402)
        _, field = simulator._draw_errors_multi(
            0, theta, theta[:, [0, 12, 13]], theta[:, 1])
        same_impact_cells = torch.corrcoef(field[:, 0, :2].T)[0, 1].item()
        same_cell_impacts = torch.corrcoef(field[:, :2, 0].T)[0, 1].item()
        self.assertLess(abs(same_impact_cells), .08)
        self.assertAlmostEqual(same_cell_impacts, .6, delta=.08)

    def test_explicit_seed_repeats_and_seedless_private_stream_advances(self):
        event, multi = tiny_design()
        theta = JointNuggetMultiTPrior().sample(7)
        theta[:, ETA_INDEX] = .5
        simulator = JointNuggetMultiTSimulator([event], [multi])
        first = simulator.simulate(theta, subset="All", seed=2403,
                                   log_scale=False)
        again = simulator.simulate(theta, subset="All", seed=2403,
                                   log_scale=False)
        self.assertTrue(torch.equal(first["total"], again["total"]))
        self.assertTrue(torch.equal(first["poly"], again["poly"]))

        simulator._joint_nugget_outer_seed = 2404
        simulator._joint_nugget_generators = {}
        a = simulator._iid_field(0, torch.Size([3, 3, 4]))
        b = simulator._iid_field(0, torch.Size([3, 3, 4]))
        self.assertFalse(torch.equal(a, b))
        simulator._joint_nugget_outer_seed = 2404
        simulator._joint_nugget_generators = {}
        self.assertTrue(torch.equal(a, simulator._iid_field(
            0, torch.Size([3, 3, 4]))))

    def test_observed_tokens_are_redacted_before_json_decode(self):
        payload = b'[{"observed":123,"x":1},{"observed":-4.5e2,"x":2}]'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "impact.json"
            path.write_bytes(payload)
            decoded, provenance = SCREEN._redact_observed_json_bytes(
                path.read_bytes())
        self.assertIsNone(decoded[0]["observed"])
        self.assertIsNone(decoded[1]["observed"])
        self.assertEqual(provenance[
            "observed_values_replaced_before_json_decode"], 2)
        self.assertEqual(provenance["decoded_numeric_observed_values"], 0)

    def test_unaligned_event_polygons_are_excluded_but_totals_remain(self):
        events, impacts = [], []
        for index in range(3):
            event, multi = tiny_design()
            event = replace(
                event, event_id=index + 1, name=f"tiny_{index}")
            multi = replace(
                multi, event_id=index + 1, name=f"tiny_{index}",
                aligned=index != 0)
            events.append(event)
            impacts.append(multi)
        simulator = JointNuggetMultiTSimulator(events, impacts)
        availability = torch.ones(3, len(IMPACT_TYPES), dtype=torch.bool)
        design = SCREEN.make_design(
            events, impacts, availability, simulator)
        stale = design["event_index"] == 0
        self.assertFalse(bool(design["usable"][stale].any()))
        self.assertTrue(bool(design["usable"][~stale].all()))
        self.assertTrue(bool(design["total_available"].all()))
        self.assertEqual(design["aligned_event"].tolist(), [False, True, True])


if __name__ == "__main__":
    unittest.main()
