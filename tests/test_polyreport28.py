import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.polyreport28 import (
    PositivePolygonReportingStudentSimulator,
    PositivePolygonReportingPrior,
    apply_positive_polygon_reporting,
    build_polygon_reporting_design,
    canonical_int_counts,
    relation_diagnostics,
)
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator


def tiny_event():
    return Event(
        event_id=1, name="phase28-tiny", flag="Train",
        pop=torch.ones(4), covs=torch.zeros(4, 5),
        haz_mmi=torch.full((4, 1), 7.0), night=torch.zeros(1),
        first_haz=torch.zeros(1), first_haz_night=torch.zeros(1),
        exposed_idx=torch.arange(4), nrow=1, ncol=4,
        total_mort=float("nan"), poly_obs=torch.full((5,), torch.nan),
        poly_cell_idx=[
            torch.tensor([0]), torch.tensor([0, 1]),
            torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([]),
        ], poly_empty=torch.tensor([False, False, False, False, True]))


class PolygonReporting28Tests(unittest.TestCase):
    def test_prior_support(self):
        torch.manual_seed(28)
        prior = PositivePolygonReportingPrior()
        theta = prior.sample(256, reporting_generator=torch.Generator().manual_seed(29))
        self.assertEqual(theta.shape, (256, 14))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        theta[0, 13] = 1.01
        self.assertFalse(prior.within_support(theta[:1]).any())

    def test_exact_null_does_not_consume_rng(self):
        counts = torch.tensor([[0, 1, 7, 0], [2, 0, 9, 0]], dtype=torch.int64)
        empty = torch.tensor([False, False, False, True])
        generator = torch.Generator().manual_seed(281)
        state = generator.get_state().clone()
        result = apply_positive_polygon_reporting(
            counts, 0.0, empty, generator=generator)
        self.assertTrue(torch.equal(result.polygons, counts))
        self.assertTrue(torch.equal(generator.get_state(), state))
        self.assertFalse(result.changed.any())

    def test_zero_and_positive_support_and_structural_empty(self):
        counts = torch.tensor([[0, 1, 7, 0], [2, 0, 9, 0]], dtype=torch.int64)
        empty = torch.tensor([False, False, False, True])
        result = apply_positive_polygon_reporting(
            counts, torch.tensor([1.0, .8]), empty,
            generator=torch.Generator().manual_seed(282))
        self.assertTrue(torch.equal(result.polygons[counts == 0], counts[counts == 0]))
        self.assertTrue((result.polygons[counts > 0] >= 1).all())
        self.assertTrue((result.polygons[:, empty] == 0).all())
        self.assertEqual(result.polygons.dtype, torch.int64)

    def test_large_count_boundary_is_not_float32_rounded(self):
        counts = torch.tensor([[16_777_216, 16_777_217, 9_007_199_254_740_991]],
                              dtype=torch.int64)
        empty = torch.zeros(3, dtype=torch.bool)
        normals = torch.zeros((1, 3), dtype=torch.float64)
        null = apply_positive_polygon_reporting(
            counts, 0.0, empty, standard_normal=normals)
        self.assertTrue(torch.equal(null.polygons, counts))
        moved = apply_positive_polygon_reporting(
            counts, .01, empty, standard_normal=normals)
        expected = torch.round(
            counts.to(torch.float64) * torch.exp(torch.tensor(-.5e-4,
                                                               dtype=torch.float64)))
        self.assertTrue(torch.equal(moved.polygons, expected.to(torch.int64)))
        self.assertEqual(int(null.polygons[0, 1]), 16_777_217)

    def test_rejects_logs_and_nonintegral_input(self):
        with self.assertRaises(ValueError):
            canonical_int_counts(torch.tensor([[2.3, 4.0]]))
        with self.assertRaises(ValueError):
            canonical_int_counts(torch.tensor([2.0, 4.0]))

    def test_rng_reproducible_and_separate(self):
        counts = torch.arange(1, 21, dtype=torch.int64)[None, :].repeat(3, 1)
        empty = torch.zeros(20, dtype=torch.bool)
        one = apply_positive_polygon_reporting(
            counts, .7, empty, generator=torch.Generator().manual_seed(283))
        two = apply_positive_polygon_reporting(
            counts, .7, empty, generator=torch.Generator().manual_seed(283))
        three = apply_positive_polygon_reporting(
            counts, .7, empty, generator=torch.Generator().manual_seed(284))
        self.assertTrue(torch.equal(one.polygons, two.polygons))
        self.assertFalse(torch.equal(one.polygons, three.polygons))

    def test_public_wrapper_has_exact_student_count_null_and_untouched_totals(self):
        event = tiny_event()
        torch.manual_seed(285)
        base_theta = StudentTPrior().sample(5)
        candidate_theta = torch.cat((base_theta, torch.zeros(5, 1)), dim=1)
        reference = StudentTSimulator([event], device="cpu").simulate(
            base_theta, subset="Train", seed=28_510, log_scale=False)
        wrapper = PositivePolygonReportingStudentSimulator(
            [event], device="cpu").simulate_counts(
                candidate_theta, subset="Train", base_seed=28_510,
                reporting_seed=28_511)
        self.assertTrue(torch.equal(
            wrapper["total"], canonical_int_counts(reference["total"])))
        self.assertTrue(torch.equal(
            wrapper["poly"], canonical_int_counts(reference["poly"])))

        candidate_theta[:, 13] = .8
        changed = PositivePolygonReportingStudentSimulator(
            [event], device="cpu").simulate_counts(
                candidate_theta, subset="Train", base_seed=28_510,
                reporting_seed=28_511)
        self.assertTrue(torch.equal(changed["total"], wrapper["total"]))
        self.assertTrue(torch.equal(changed["base_poly"], wrapper["poly"]))

    def test_overlap_design_and_relation_diagnostics(self):
        design = build_polygon_reporting_design([tiny_event()], "Train")
        # The singleton is a child of both duplicate parent records; relations
        # are record-level, not deduplicated geometry-level claims.
        self.assertEqual(len(design.nested_child), 2)
        self.assertEqual(len(design.duplicate_left), 1)
        self.assertEqual(len(design.partial_overlap_left), 2)
        self.assertEqual(int(design.structural_empty.sum()), 1)
        base = torch.tensor([[2, 5, 5, 4, 0]], dtype=torch.int64)
        diagnostic = relation_diagnostics(base, design)
        self.assertEqual(float(diagnostic["nesting_violation_rate"][0]), 0.0)
        self.assertEqual(float(diagnostic["duplicate_disagreement_rate"][0]), 0.0)
        inconsistent = torch.tensor([[6, 5, 4, 4, 0]], dtype=torch.int64)
        diagnostic = relation_diagnostics(inconsistent, design)
        self.assertEqual(float(diagnostic["nesting_violation_rate"][0]), 1.0)
        self.assertEqual(float(diagnostic["duplicate_disagreement_rate"][0]), 1.0)


if __name__ == "__main__":
    unittest.main()
