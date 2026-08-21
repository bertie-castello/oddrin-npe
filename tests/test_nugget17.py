import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.nugget17 import NuggetPrior, NuggetStudentTSimulator
from npe_oddrin.robust_sim import StudentTSimulator


def tiny_event():
    return Event(
        event_id=1, name="tiny", flag="Train", pop=torch.tensor([100., 100.]),
        covs=torch.zeros(2, 5), haz_mmi=torch.tensor([[7.], [7.]]),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.tensor([0, 1]),
        nrow=1, ncol=2, total_mort=float("nan"),
        poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0]), torch.tensor([1])],
        poly_empty=torch.tensor([False, False]))


class Nugget17Tests(unittest.TestCase):
    def test_prior_support_and_mean(self):
        torch.manual_seed(4)
        prior = NuggetPrior()
        theta = prior.sample(20_000)
        self.assertEqual(theta.shape, (20_000, 14))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertAlmostEqual(theta[:, 13].mean().item(), .2, delta=.01)
        boundary = theta[:1].clone()
        boundary[:, 13] = 0
        self.assertTrue(torch.isfinite(prior.log_prob(boundary)).all())
        boundary[:, 13] = 1
        self.assertTrue(torch.isneginf(prior.log_prob(boundary)).all())

    def test_eta_zero_is_bit_exact_student_baseline(self):
        event = tiny_event()
        torch.manual_seed(10)
        theta = NuggetPrior().sample(7)
        theta[:, 13] = 0
        base = StudentTSimulator([event])
        nugget = NuggetStudentTSimulator([event])
        expected = base.simulate(theta[:, :13], subset="All", seed=123,
                                 log_scale=False)
        got = nugget.simulate(theta, subset="All", seed=123, log_scale=False)
        self.assertTrue(torch.equal(got["total"], expected["total"]))
        self.assertTrue(torch.equal(got["poly"], expected["poly"]))

    def test_eta_one_is_repeatable_and_cellwise_independent(self):
        event = tiny_event()
        prior = NuggetPrior()
        torch.manual_seed(12)
        theta = prior.sample(8_000)
        theta[:, 0] = .7
        theta[:, 1] = 1.0
        theta[:, 12] = 30
        theta[:, 13] = 1.0
        sim = NuggetStudentTSimulator([event])
        sim._nugget_outer_seed = 777
        sim._nugget_generators = {}
        torch.manual_seed(777)
        _, xi_a = sim._draw_errors(0, theta, theta[:, 0], theta[:, 1])
        sim._nugget_outer_seed = 777
        sim._nugget_generators = {}
        torch.manual_seed(777)
        _, xi_b = sim._draw_errors(0, theta, theta[:, 0], theta[:, 1])
        self.assertTrue(torch.equal(xi_a, xi_b))
        corr = torch.corrcoef(xi_a.T)[0, 1].item()
        self.assertLess(abs(corr), .08)

    def test_seedless_calls_advance_but_explicit_seed_repeats(self):
        sim = NuggetStudentTSimulator([tiny_event()])
        torch.manual_seed(404)
        sim._nugget_outer_seed = int(torch.initial_seed())
        sim._nugget_generators = {}
        first = sim._iid_nugget(0, torch.Size([5, 2]))
        second = sim._iid_nugget(0, torch.Size([5, 2]))
        self.assertFalse(torch.equal(first, second))
        sim._nugget_outer_seed = 404
        sim._nugget_generators = {}
        repeated = sim._iid_nugget(0, torch.Size([5, 2]))
        self.assertTrue(torch.equal(first, repeated))

    def test_public_explicit_seed_is_repeatable(self):
        theta = NuggetPrior().sample(5)
        theta[:, 13] = .5
        sim = NuggetStudentTSimulator([tiny_event()])
        a = sim.simulate(theta, subset="All", seed=909, log_scale=False)
        b = sim.simulate(theta, subset="All", seed=909, log_scale=False)
        self.assertTrue(torch.equal(a["total"], b["total"]))
        self.assertTrue(torch.equal(a["poly"], b["poly"]))


if __name__ == "__main__":
    unittest.main()
