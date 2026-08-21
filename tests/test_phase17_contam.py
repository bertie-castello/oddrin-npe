import unittest

import torch

from npe_oddrin.config import LOG_OFFSET
from npe_oddrin.phase17_contam import (StudentTContaminationPrior, augment_counts,
                                       augment_log_counts,
                                       phase17_bounds,
                                       sample_report_parameters)


class Phase17ContaminationTests(unittest.TestCase):
    def setUp(self):
        count_poly = torch.tensor([[0., 2., 4., 0.], [1., 0., 3., 0.]])
        count_total = torch.tensor([[2., 4.], [1., 3.]])
        self.poly = torch.log(count_poly + LOG_OFFSET)
        self.total = torch.log(count_total + LOG_OFFSET)
        self.event = torch.tensor([0, 0, 1, 1])
        self.empty = torch.tensor([False, False, False, True])

    def test_constant_null_and_structural_empty_are_exact(self):
        extra = torch.tensor([[0., 10.], [0., 2.]])
        p, t = augment_log_counts(self.poly, self.total, extra, self.event,
                                  self.empty, variant="constant",
                                  flag_seed=7, poisson_seed=8)
        self.assertTrue(torch.equal(p, self.poly))
        self.assertTrue(torch.equal(t, self.total))

    def test_additions_match_event_totals(self):
        extra = torch.tensor([[1., 0.], [1., 0.]])
        p, t = augment_log_counts(self.poly, self.total, extra, self.event,
                                  self.empty, variant="constant",
                                  flag_seed=9, poisson_seed=10)
        dp = (torch.exp(p) - torch.exp(self.poly)).round()
        dt = (torch.exp(t) - torch.exp(self.total)).round()
        expected = torch.zeros_like(dt)
        expected.index_add_(1, self.event, dp)
        self.assertTrue(torch.equal(dt, expected))
        self.assertTrue(torch.equal(p[:, self.empty], self.poly[:, self.empty]))

    def test_covariate_seed_is_repeatable(self):
        extra = torch.tensor([[-2., -1., .5, 3.], [-3., .2, -1., 8.]])
        z = torch.tensor([[-1., 0.], [0., 1.], [1., -1.], [0., 0.]])
        a = augment_log_counts(self.poly, self.total, extra, self.event,
                               self.empty, variant="covariate",
                               covariates=z, flag_seed=123, poisson_seed=456)
        b = augment_log_counts(self.poly, self.total, extra, self.event,
                               self.empty, variant="covariate",
                               covariates=z, flag_seed=123, poisson_seed=456)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_untouched_arbitrary_float_logs_are_bit_exact(self):
        # These are deliberately not log-integer values.  pi=0 must never pass
        # them through an exp/log round trip.
        poly = self.poly.clone()
        total = self.total.clone()
        poly[0, 1] = torch.tensor(17.123456)
        total[0, 0] = torch.tensor(18.234568)
        extra = torch.tensor([[0., 10.], [0., 2.]])
        p, t = augment_log_counts(poly, total, extra, self.event,
                                  self.empty, variant="constant",
                                  flag_seed=7, poisson_seed=8)
        self.assertTrue(torch.equal(p, poly))
        self.assertTrue(torch.equal(t, total))

    def test_chunk_size_does_not_change_private_streams(self):
        poly = self.poly.repeat(11, 1)
        total = self.total.repeat(11, 1)
        extra = torch.tensor([[.4, 3.], [.1, 8.]]).repeat(11, 1)
        a = augment_log_counts(poly, total, extra, self.event, self.empty,
                               variant="constant", flag_seed=12,
                               poisson_seed=34, chunk=1)
        b = augment_log_counts(poly, total, extra, self.event, self.empty,
                               variant="constant", flag_seed=12,
                               poisson_seed=34, chunk=4096)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_high_log_update_never_inverts_the_stored_count(self):
        poly = self.poly.clone()
        total = self.total.clone()
        poly[0, 0] = torch.tensor(16.118095)  # deliberately precision-limited
        extra = torch.tensor([[1., 2.], [0., 2.]])
        got, _ = augment_log_counts(poly, total, extra, self.event, self.empty,
                                    variant="constant", flag_seed=2,
                                    poisson_seed=3)
        # The private Poisson draw determines d; recover d from a parallel raw
        # zero-base call and compare the exact stored-space logaddexp identity.
        raw_poly = torch.zeros_like(poly)
        raw_total = torch.zeros_like(total)
        raw, _ = augment_counts(raw_poly, raw_total, extra, self.event,
                                self.empty, variant="constant", flag_seed=2,
                                poisson_seed=3)
        d = raw[0, 0].to(torch.float64)
        expected = torch.logaddexp(poly[0, 0].to(torch.float64), d.log()).to(poly.dtype)
        self.assertEqual(got[0, 0].item(), expected.item())

    def test_raw_count_augmentation_is_exact(self):
        poly = (torch.exp(self.poly) - LOG_OFFSET).round()
        total = (torch.exp(self.total) - LOG_OFFSET).round()
        extra = torch.tensor([[1., 0.], [1., 0.]])
        p, t = augment_counts(poly, total, extra, self.event, self.empty,
                              variant="constant", flag_seed=9,
                              poisson_seed=10)
        poly_i = poly.to(torch.int64)
        total_i = total.to(torch.int64)
        delta = p - poly_i
        expected = torch.zeros_like(t)
        expected.index_add_(1, self.event, delta)
        self.assertTrue(torch.equal(t - total_i, expected))

    def test_raw_plus_one_above_float32_integer_boundary(self):
        poly = torch.tensor([[16_777_216.]], dtype=torch.float32)
        total = poly.clone()
        extra = torch.tensor([[1., 0.]])
        p, t = augment_counts(poly, total, extra, torch.tensor([0]),
                              torch.tensor([False]), variant="constant",
                              flag_seed=1, poisson_seed=2)
        self.assertEqual(p.dtype, torch.int64)
        self.assertEqual(t.dtype, torch.int64)
        self.assertEqual(p.item(), 16_777_217)
        self.assertEqual(t.item(), 16_777_217)

    def test_private_parameter_stream_and_prior_support(self):
        a = sample_report_parameters(20, "constant", seed=4)
        b = sample_report_parameters(20, "constant", seed=4)
        self.assertTrue(torch.equal(a, b))
        prior = StudentTContaminationPrior("constant")
        torch.manual_seed(11)
        theta = prior.sample(32)
        self.assertEqual(theta.shape, (32, 15))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertEqual(phase17_bounds("covariate")[16], (0.0, 20.0))


if __name__ == "__main__":
    unittest.main()
