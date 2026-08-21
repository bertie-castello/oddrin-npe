"""Synthetic-only Phase22 tests; no project outcome loader is invoked."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from npe_oddrin.active_r_threshold22 import (
    ActiveRThresholdStudentTPrior, ActiveRThresholdStudentTSimulator,
    active_r_h0, active_r_latent_damage, randomized_sbc_ranks,
    thesis_python_latent_damage,
)
from npe_oddrin.config import MMI_THRESHOLD
from npe_oddrin.data import Event
from npe_oddrin.robust_sim import StudentTSimulator
from scripts.phase22_active_r_threshold import (
    BANK_BATCH, BANK_SEED0, _finish_interrupted_bank_pair,
    _validation_indices,
)


def _event(mmi=None):
    if mmi is None:
        mmi = torch.tensor([
            [4.0, 4.3], [4.3001, 5.2], [6.0, float("nan")], [7.5, 8.0],
        ])
    return Event(
        event_id=1, name="synthetic", flag="Train",
        pop=torch.tensor([100., 80., 60., 40.]),
        covs=torch.tensor([[1., 0., 0., 0., 0.],
                           [0., 1., 0., 0., 0.],
                           [0., 0., 1., 0., 0.],
                           [0., 0., 0., 1., 0.]]),
        haz_mmi=mmi, night=torch.tensor([-.5, .5]),
        first_haz=torch.tensor([.5, -.5]),
        first_haz_night=torch.tensor([-.25, -.25]),
        exposed_idx=torch.arange(4), nrow=2, ncol=2,
        total_mort=float("nan"), poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.zeros(2, dtype=torch.bool))


def _theta(rows=3):
    value = torch.tensor([
        .55, .35, 10.8, 1.2, .1, -.1, .05, 0., 0., .1, -.1, .05, 8.0,
    ])
    return value.repeat(rows, 1)


class ActiveRThreshold22Tests(unittest.TestCase):
    def test_strict_h0_boundary_matches_model_r(self):
        mmi = torch.tensor([4.0, MMI_THRESHOLD, MMI_THRESHOLD + 1e-4, 7.0],
                           dtype=torch.float64)
        expected = torch.tensor([0.0, 0.0, MMI_THRESHOLD + 1e-4, 7.0],
                                dtype=torch.float64)
        self.assertTrue(torch.equal(active_r_h0(mmi), expected))

    def test_formula_adds_every_vulnerability_and_error_after_h0(self):
        mmi = torch.tensor([4.0, 5.0])
        args = (torch.tensor([1., 2.]), torch.tensor([.1, .2]),
                torch.tensor([-.3, .4]), torch.tensor([.5, -.6]))
        actual = active_r_latent_damage(mmi, *args)
        expected = active_r_h0(mmi) + sum(args)
        self.assertTrue(torch.allclose(actual, expected))
        thesis = thesis_python_latent_damage(mmi, *args)
        # Below I0 active R leaks the additive terms; whole-D threshold is 0.
        self.assertAlmostEqual(float(actual[0]), 1.3, places=6)
        self.assertEqual(float(thesis[0]), 0.0)
        self.assertAlmostEqual(float(actual[1]), float(thesis[1]), places=6)

    def test_preprocessing_equals_manual_h0_reference_and_rng_state(self):
        event = _event()
        candidate = ActiveRThresholdStudentTSimulator([event])
        manual_event = replace(event, haz_mmi=active_r_h0(event.haz_mmi))
        reference = StudentTSimulator(
            [manual_event], apply_mmi_threshold=False)
        theta = _theta()
        candidate_result = candidate.simulate(
            theta, subset="Train", seed=22_001, log_scale=False)
        candidate_rng = torch.random.get_rng_state().clone()
        reference_result = reference.simulate(
            theta, subset="Train", seed=22_001, log_scale=False)
        reference_rng = torch.random.get_rng_state().clone()
        self.assertTrue(torch.equal(candidate_result["total"],
                                    reference_result["total"]))
        self.assertTrue(torch.equal(candidate_result["poly"],
                                    reference_result["poly"]))
        self.assertTrue(torch.equal(candidate_rng, reference_rng))

    def test_public_seed_replay_and_no_new_prior_parameter(self):
        event = _event()
        simulator = ActiveRThresholdStudentTSimulator([event])
        theta = _theta(5)
        first = simulator.simulate(theta, seed=22_002, log_scale=False)
        second = simulator.simulate(theta, seed=22_002, log_scale=False)
        self.assertTrue(torch.equal(first["total"], second["total"]))
        self.assertTrue(torch.equal(first["poly"], second["poly"]))
        torch.manual_seed(22_003)
        prior = ActiveRThresholdStudentTPrior().sample(7)
        self.assertEqual(prior.shape, (7, 13))
        self.assertTrue(((prior[:, 12] >= 2) & (prior[:, 12] <= 30)).all())

    def test_phase22_rejects_ambiguous_threshold_configuration(self):
        with self.assertRaises(ValueError):
            ActiveRThresholdStudentTSimulator(
                [_event()], apply_mmi_threshold=True)

    def test_randomized_sbc_rank_uses_only_explicit_tie_stream(self):
        posterior = torch.tensor([
            [[0., 3.], [1., 3.], [2., 4.], [3., 5.]],
            [[5., 0.], [6., 1.], [7., 2.], [8., 3.]],
        ])
        truth = torch.tensor([[2., 3.], [4., 4.]])
        global_before = torch.random.get_rng_state().clone()
        first = randomized_sbc_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(22_004))
        second = randomized_sbc_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(22_004))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))
        self.assertTrue(torch.all((first >= 0) & (first <= 1)))
        # Truth 4 is below every first-parameter draw in observation two.
        self.assertLess(float(first[1, 0]), 1 / 5)

    def test_validation_indices_reproduce_train_npe_split(self):
        global_before = torch.random.get_rng_state().clone()
        actual = _validation_indices(1_000, 22_005)
        torch.manual_seed(22_005)
        expected = torch.randperm(1_000)[:100]
        self.assertTrue(torch.equal(actual, expected))
        # The helper uses a private stream and does not perturb the global one;
        # restore the explicit reference draw before testing this invariant.
        torch.random.set_rng_state(global_before)
        before = torch.random.get_rng_state().clone()
        _validation_indices(1_000, 22_005)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_interrupted_two_chunk_pass_replays_exactly(self):
        class TinyPrior:
            def sample(self, n):
                return torch.rand(n, 2)

        class TinySimulator:
            def simulate(self, theta, subset="All"):
                self.assert_subset = subset
                return {"total": theta.sum(1, keepdim=True),
                        "poly": torch.column_stack((theta[:, 0], theta[:, 1],
                                                    theta.sum(1)))}

        prior, simulator = TinyPrior(), TinySimulator()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(BANK_SEED0)
            theta = prior.sample(BANK_BATCH)
            simulated = simulator.simulate(theta)
            clean = {"theta": theta, "total": simulated["total"],
                     "poly": simulated["poly"]}
            torch.save({key: value[:512] for key, value in clean.items()},
                       root / "chunk_0000.pt")
            self.assertTrue(_finish_interrupted_bank_pair(
                root, simulator, prior, 1))
            repaired = torch.load(
                root / "chunk_0001.pt", map_location="cpu", weights_only=True)
            for key, value in clean.items():
                self.assertTrue(torch.equal(repaired[key], value[512:]))

            # A changed first half must fail closed and never create a later
            # replacement when replay no longer proves identity.
            (root / "chunk_0001.pt").unlink()
            broken = torch.load(
                root / "chunk_0000.pt", map_location="cpu", weights_only=True)
            broken["theta"][0, 0] += 1
            torch.save(broken, root / "chunk_0000.pt")
            with self.assertRaises(RuntimeError):
                _finish_interrupted_bank_pair(root, simulator, prior, 1)
            self.assertFalse((root / "chunk_0001.pt").exists())


if __name__ == "__main__":
    unittest.main()
