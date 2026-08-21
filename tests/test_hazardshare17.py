import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.hazardshare17 import (HazardSharePrior,
                                      HazardShareStudentTSimulator)
from npe_oddrin.robust_sim import StudentTSimulator


def event(hazards):
    return Event(
        event_id=hazards, name=f"h{hazards}", flag="Train",
        pop=torch.tensor([100., 200., 100.]), covs=torch.zeros(3, 5),
        haz_mmi=torch.full((3, hazards), 7.), night=torch.zeros(hazards),
        first_haz=torch.zeros(hazards), first_haz_night=torch.zeros(hazards),
        exposed_idx=torch.arange(3), nrow=1, ncol=3, total_mort=float("nan"),
        poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2])],
        poly_empty=torch.tensor([False, False]))


class HazardShare17Tests(unittest.TestCase):
    def test_prior_and_shared_boundary_density(self):
        prior = HazardSharePrior()
        torch.manual_seed(4)
        theta = prior.sample(10_000)
        self.assertAlmostEqual((1 - theta[:, 13]).mean().item(), .2, delta=.01)
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        theta[:1, 13] = 1
        self.assertTrue(torch.isfinite(prior.log_prob(theta[:1])).all())

    def test_phi_one_is_exact_for_multihazard(self):
        e = event(3)
        theta = HazardSharePrior().sample(9)
        theta[:, 13] = 1
        base = StudentTSimulator([e])
        share = HazardShareStudentTSimulator([e])
        expected = base.simulate(theta[:, :13], subset="All", seed=91,
                                 log_scale=False)
        got = share.simulate(theta, subset="All", seed=91, log_scale=False)
        self.assertTrue(torch.equal(got["total"], expected["total"]))
        self.assertTrue(torch.equal(got["poly"], expected["poly"]))

    def test_single_hazard_is_exact_for_every_phi(self):
        e = event(1)
        theta = HazardSharePrior().sample(7)
        theta[:, 13] = torch.linspace(.01, 1, 7)
        base = StudentTSimulator([e])
        share = HazardShareStudentTSimulator([e])
        expected = base.simulate(theta[:, :13], subset="All", seed=92,
                                 log_scale=False)
        got = share.simulate(theta, subset="All", seed=92, log_scale=False)
        self.assertTrue(torch.equal(got["total"], expected["total"]))
        self.assertTrue(torch.equal(got["poly"], expected["poly"]))

    def test_nontrivial_share_is_seed_repeatable(self):
        theta = HazardSharePrior().sample(6)
        theta[:, 13] = .5
        sim = HazardShareStudentTSimulator([event(2)])
        a = sim.simulate(theta, subset="All", seed=93, log_scale=False)
        b = sim.simulate(theta, subset="All", seed=93, log_scale=False)
        self.assertTrue(torch.equal(a["total"], b["total"]))
        self.assertTrue(torch.equal(a["poly"], b["poly"]))


if __name__ == "__main__":
    unittest.main()
