"""Synthetic CPU invariants for the isolated Phase26 mechanism."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from npe_oddrin.data import Event, ImpactObs, IMPACT_TYPES, MultiImpact
from npe_oddrin.jointhazardshare26 import (
    PHI_INDEX, JointHazardShareMultiTPrior,
    JointHazardShareMultiTSimulator,
)
from npe_oddrin.multisim import MultiStudentTSimulator


SCRIPT = (Path(__file__).resolve().parents[1]
          / "scripts/phase26_joint_hazardshare_screen.py")
SPEC = importlib.util.spec_from_file_location(
    "phase26_joint_hazardshare_screen", SCRIPT)
SCREEN = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SCREEN)


def tiny_design(hazards: int = 3):
    cells = 4
    hazard = torch.full((cells, hazards), 7.0)
    event = Event(
        event_id=hazards, name=f"tiny_h{hazards}", flag="Train",
        pop=torch.tensor([100., 120., 90., 110.]),
        covs=torch.zeros(cells, 5), haz_mmi=hazard,
        night=torch.zeros(hazards), first_haz=torch.zeros(hazards),
        first_haz_night=torch.zeros(hazards),
        exposed_idx=torch.arange(cells), nrow=2, ncol=2,
        total_mort=float("nan"), poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.tensor([False, False]))
    observations = []
    for impact in IMPACT_TYPES:
        observations.extend((
            ImpactObs(impact, "a", float("nan"), None, False, None,
                      torch.tensor([0, 1])),
            ImpactObs(impact, "b", float("nan"), None, False, None,
                      torch.tensor([2, 3])),
        ))
    multi = MultiImpact(
        event_id=hazards, name=f"tiny_h{hazards}", flag="Train",
        n_cells=cells, aligned=True, has_buildings=True,
        obs=observations,
        n_buildings=torch.tensor([30., 40., 20., 35.]))
    return event, multi


class JointHazardShare26Tests(unittest.TestCase):
    def test_prior_support_and_exact_null_boundary(self):
        torch.manual_seed(2601)
        prior = JointHazardShareMultiTPrior()
        theta = prior.sample(20_000)
        self.assertEqual(theta.shape, (20_000, 21))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertAlmostEqual(
            (1 - theta[:, PHI_INDEX]).mean().item(), .2, delta=.01)
        null = theta[:1].clone()
        null[:, PHI_INDEX] = 1
        self.assertTrue(prior.within_support(null).all())
        self.assertTrue(torch.isfinite(prior.log_prob(null)).all())
        excluded = theta[:1].clone()
        excluded[:, PHI_INDEX] = 0
        self.assertFalse(prior.within_support(excluded).any())
        self.assertTrue(torch.isneginf(prior.log_prob(excluded)).all())

    def test_phi_one_is_bit_exact_joint_student_for_multihazard(self):
        event, multi = tiny_design(3)
        torch.manual_seed(2602)
        theta = JointHazardShareMultiTPrior().sample(17)
        theta[:, PHI_INDEX] = 1
        base = MultiStudentTSimulator([event], [multi])
        candidate = JointHazardShareMultiTSimulator([event], [multi])
        expected = base.simulate(
            theta[:, :PHI_INDEX], subset="All", seed=26_020,
            log_scale=False)
        actual = candidate.simulate(
            theta, subset="All", seed=26_020, log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_single_hazard_is_bit_exact_for_every_phi(self):
        event, multi = tiny_design(1)
        torch.manual_seed(2603)
        theta = JointHazardShareMultiTPrior().sample(13)
        theta[:, PHI_INDEX] = torch.linspace(.01, 1, len(theta))
        base = MultiStudentTSimulator([event], [multi])
        candidate = JointHazardShareMultiTSimulator([event], [multi])
        expected = base.simulate(
            theta[:, :PHI_INDEX], subset="All", seed=26_030,
            log_scale=False)
        actual = candidate.simulate(
            theta, subset="All", seed=26_030, log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_field_algebra_preserves_margins_and_scales_cross_hazard_covariance(self):
        rows, rho, phi = 40_000, .55, .36
        generator = torch.Generator().manual_seed(2604)
        raw = [torch.randn(rows, 3, 1, generator=generator)
               for _ in range(3)]
        chol = JointHazardShareMultiTSimulator._corr_chol(
            torch.full((rows,), rho), torch.float32, torch.device("cpu"))
        shared, first_specific, second_specific = [
            chol @ value for value in raw]
        first = JointHazardShareMultiTSimulator.mix_local_fields(
            torch.full((rows,), phi), shared, first_specific)
        second = JointHazardShareMultiTSimulator.mix_local_fields(
            torch.full((rows,), phi), shared, second_specific)
        same_hazard_cross_impact = torch.corrcoef(
            first[:, :2, 0].T)[0, 1].item()
        same_impact_cross_hazard = torch.corrcoef(torch.stack((
            first[:, 0, 0], second[:, 0, 0])))[0, 1].item()
        cross_hazard_cross_impact = torch.corrcoef(torch.stack((
            first[:, 0, 0], second[:, 1, 0])))[0, 1].item()
        self.assertAlmostEqual(first[:, 0, 0].var().item(), 1, delta=.04)
        self.assertAlmostEqual(same_hazard_cross_impact, rho, delta=.03)
        self.assertAlmostEqual(same_impact_cross_hazard, phi, delta=.03)
        self.assertAlmostEqual(
            cross_hazard_cross_impact, phi * rho, delta=.03)

    def test_nonnull_seed_repeatability_and_count_conservation(self):
        event, multi = tiny_design(3)
        torch.manual_seed(2605)
        theta = JointHazardShareMultiTPrior().sample(23)
        theta[:, PHI_INDEX] = .4
        simulator = JointHazardShareMultiTSimulator([event], [multi])
        first = simulator.simulate(
            theta, subset="All", seed=26_050, log_scale=False)
        repeated = simulator.simulate(
            theta, subset="All", seed=26_050, log_scale=False)
        changed = simulator.simulate(
            theta, subset="All", seed=26_051, log_scale=False)
        self.assertTrue(torch.equal(first["total"], repeated["total"]))
        self.assertTrue(torch.equal(first["poly"], repeated["poly"]))
        self.assertFalse(torch.equal(first["total"], changed["total"]))
        self.assertTrue(torch.equal(first["total"], first["total"].round()))
        population = int(event.pop.round().sum())
        buildings = int(multi.n_buildings.round().sum())
        self.assertTrue(bool((first["total"][:, 0, 0]
                              + first["total"][:, 0, 1] <= population).all()))
        self.assertTrue(bool((first["total"][:, 0, 2] <= buildings).all()))

    def test_private_specific_field_does_not_advance_base_rng(self):
        event, multi = tiny_design(2)
        simulator = JointHazardShareMultiTSimulator([event], [multi])
        simulator._hazard_share_outer_seed = 26_060
        torch.manual_seed(2606)
        state = torch.random.get_rng_state().clone()
        first = simulator._specific_field(0, 0, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        second = simulator._specific_field(0, 0, 7)
        self.assertTrue(torch.equal(first, second))
        other_hazard = simulator._specific_field(0, 1, 7)
        self.assertFalse(torch.equal(first, other_hazard))

        torch.manual_seed(2607)
        theta = JointHazardShareMultiTPrior().sample(5)
        theta[:, PHI_INDEX] = .5
        seedless_first = simulator.simulate(
            theta, subset="All", log_scale=False)
        seedless_second = simulator.simulate(
            theta, subset="All", log_scale=False)
        self.assertFalse(torch.equal(
            seedless_first["total"], seedless_second["total"]))

    def test_overlap_score_is_outcome_blind_population_weighted_pair_share(self):
        event, _ = tiny_design(2)
        event.haz_mmi[:] = torch.tensor([
            [7., 7.], [7., 3.], [3., 7.], [3., 3.]])
        # Only cell zero has both hazards above threshold; weight 100 of 420.
        self.assertAlmostEqual(SCREEN._overlap_score(event), 100 / 420)
        self.assertAlmostEqual(
            SCREEN._overlap_score(event, torch.tensor([0, 1])), 100 / 220)
        source = SCRIPT.read_text()
        self.assertNotIn("load_events_cached", source)
        self.assertNotIn("multi_observed_vectors", source)


if __name__ == "__main__":
    unittest.main()
