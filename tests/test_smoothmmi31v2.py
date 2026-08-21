"""Regression tests for the isolated Phase31 smooth-MMI v2 correction."""

from __future__ import annotations

import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator
from npe_oddrin.smoothmmi31v2 import (
    SmoothMMIThresholdStudentTSimulatorV2,
    safely_activate_whole_predictor)


def pathological_event() -> Event:
    covariates = torch.zeros(4, 5)
    covariates[0, 0] = -torch.inf
    return Event(
        event_id=31, name="phase31-smooth-v2-pathology", flag="Train",
        pop=torch.tensor([100., 120., 90., 110.]), covs=covariates,
        # Cell zero is valid/active in hazard 1 and invalid in hazard 2.
        haz_mmi=torch.tensor([[4.5, float("nan")], [4.1, 4.2],
                              [4.45, 4.6], [7.0, 7.0]]),
        night=torch.zeros(2), first_haz=torch.zeros(2),
        first_haz_night=torch.zeros(2), exposed_idx=torch.arange(4),
        nrow=2, ncol=2, total_mort=float("nan"),
        poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.tensor([False, False]))


class SmoothMMI31V2Tests(unittest.TestCase):
    def test_safe_activation_masks_zero_times_infinity(self):
        complete = torch.tensor([[torch.inf, -torch.inf, 4.0, -6.0]])
        activation = torch.tensor([[0.0, 1.0, .5, .5]])
        valid = torch.tensor([True, False, True, True])
        actual = safely_activate_whole_predictor(
            complete, activation, valid)
        self.assertTrue(torch.equal(actual, torch.tensor([[0., 0., 2., -3.]])))
        self.assertTrue(bool(torch.isfinite(actual).all()))

    def test_positive_active_cells_retain_literal_product(self):
        complete = torch.tensor([[torch.inf, -torch.inf, 3.0]])
        activation = torch.tensor([[.25, .75, .4]])
        valid = torch.ones(3, dtype=torch.bool)
        actual = safely_activate_whole_predictor(
            complete, activation, valid)
        expected = activation * complete
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(bool(torch.isnan(actual).any()))

    def test_pathological_multihazard_positive_width_is_repeatable_raw_count(self):
        event = pathological_event()
        torch.manual_seed(31_401)
        base = StudentTPrior().sample(16)
        base[:, 4] = torch.linspace(-.3, .3, len(base))
        theta = torch.cat((base, torch.full((len(base), 1), .2)), dim=1)
        simulator = SmoothMMIThresholdStudentTSimulatorV2(
            [event], device="cpu")
        one = simulator.simulate(theta, "All", seed=31_402, log_scale=False)
        two = simulator.simulate(theta, "All", seed=31_402, log_scale=False)
        for key in ("total", "poly"):
            self.assertTrue(torch.equal(one[key], two[key]))
            self.assertTrue(bool(torch.isfinite(one[key]).all()))
            self.assertTrue(torch.equal(one[key], one[key].round()))
            self.assertFalse(bool((one[key] < 0).any()))

    def test_pathological_width_zero_is_bit_exact_student_null(self):
        event = pathological_event()
        torch.manual_seed(31_403)
        theta = StudentTPrior().sample(12)
        theta[:, 4] = torch.linspace(-.3, .3, len(theta))
        augmented = torch.cat((theta, torch.zeros(len(theta), 1)), dim=1)
        base = StudentTSimulator([event], device="cpu")
        candidate = SmoothMMIThresholdStudentTSimulatorV2(
            [event], device="cpu")
        expected = base.simulate(theta, "All", seed=31_404, log_scale=False)
        actual = candidate.simulate(
            augmented, "All", seed=31_404, log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_runner_namespace_is_isolated(self):
        from scripts import phase31_smooth_mmi_v2 as runner
        self.assertEqual(runner.VARIANT, "smooth_mmi_v2")
        self.assertIn("simbank_phase31_smooth_mmi_v2_t", str(runner.BANK_DIR))
        self.assertEqual(runner.PLAN_PATH.name,
                         "phase31_smooth_mmi_v2_bank.json")
        self.assertNotEqual(runner.BANK_DIR.name,
                            "simbank_phase31_smooth_mmi_t")


if __name__ == "__main__":
    unittest.main()
