import unittest

import torch

from npe_oddrin.config import LOG_OFFSET
from npe_oddrin.data import Event
from npe_oddrin.rescue18 import (
    apply_rescue_counts, augment_log_counts, beta14_log_prob,
    build_rescue_design, rescue_probability,
)


def _event(name, polygons, *, n_cells=4):
    matrix_mmi = torch.full((n_cells, 1), 8.0)
    return Event(
        event_id=1 if name == "one" else 2, name=name, flag="Train",
        pop=torch.tensor([100.0, 200.0, 150.0, 50.0])[:n_cells],
        covs=torch.zeros(n_cells, 5), haz_mmi=matrix_mmi,
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(n_cells),
        nrow=1, ncol=n_cells, total_mort=float("nan"),
        poly_obs=torch.full((len(polygons),), torch.nan),
        poly_cell_idx=[torch.tensor(value, dtype=torch.long)
                       for value in polygons],
        poly_empty=torch.tensor([not len(value) for value in polygons]))


def tiny_events():
    # First event has strict nesting p0 < p1 and overlap at cell 0.
    first = _event("one", ([0], [0, 1], [2, 3]), n_cells=4)
    # Second event is a true two-polygon partition.
    second = _event("two", ([0, 1], [2]), n_cells=3)
    return [first, second]


class Rescue18Tests(unittest.TestCase):
    def test_design_is_outcome_blind_bounded_and_stable(self):
        events = tiny_events()
        one = build_rescue_design(events)
        events[0].total_mort = 999.0
        events[0].poly_obs = torch.tensor([9.0, 8.0, 7.0])
        two = build_rescue_design(events)
        self.assertEqual(one.digest, two.digest)
        self.assertTrue(torch.all(one.event_scores > 0))
        self.assertTrue(torch.all(one.event_scores <= 3))
        for probability in one.cell_probabilities:
            self.assertAlmostEqual(float(probability.sum()), 1.0, places=12)

    def test_exact_null_preserves_values_and_both_rng_streams(self):
        design = build_rescue_design(tiny_events())
        total = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
        poly = torch.tensor([[0.0, 0.0, 0.0, 2.0, 0.0],
                             [0.0, 0.0, 0.0, 0.0, 0.0]])
        occurrence = torch.Generator().manual_seed(10)
        allocation = torch.Generator().manual_seed(11)
        before_occurrence = occurrence.get_state().clone()
        before_allocation = allocation.get_state().clone()
        result = apply_rescue_counts(
            total, poly, 0.0, design, occurrence_generator=occurrence,
            allocation_generator=allocation)
        self.assertTrue(torch.equal(result.total, total))
        self.assertTrue(torch.equal(result.polygons, poly))
        self.assertTrue(torch.equal(before_occurrence, occurrence.get_state()))
        self.assertTrue(torch.equal(before_allocation, allocation.get_state()))

    def test_one_hot_common_cell_rescue_and_positive_invariance(self):
        design = build_rescue_design(tiny_events())
        total = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
        poly = torch.tensor([[0.0, 0.0, 0.0, 2.0, 0.0],
                             [0.0, 0.0, 0.0, 0.0, 0.0]])
        global_before = torch.random.get_rng_state().clone()
        result = apply_rescue_counts(
            total, poly, 1.0, design,
            occurrence_generator=torch.Generator().manual_seed(20),
            allocation_generator=torch.Generator().manual_seed(21))
        expected = total == 0
        self.assertTrue(torch.equal(result.injected, expected))
        self.assertTrue(torch.equal(result.total - total, expected.float()))
        self.assertTrue(torch.equal(
            result.polygons - poly, result.polygon_increment))
        # Positive second event in row zero is entirely untouched.
        self.assertEqual(float(result.total[0, 1]), 2.0)
        self.assertTrue(torch.equal(result.polygons[0, 3:], poly[0, 3:]))
        # Nested child increment can never exceed its parent.
        self.assertTrue(torch.all(
            result.polygon_increment[:, 0]
            <= result.polygon_increment[:, 1]))
        # The second event is a partition, so its polygon increment sums to its
        # event increment in exact count arithmetic.
        self.assertTrue(torch.equal(
            result.polygon_increment[:, 3:].sum(1),
            (result.total - total)[:, 1]))
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))

    def test_common_uniform_ladder_is_nested(self):
        design = build_rescue_design(tiny_events())
        total = torch.zeros(256, 2)
        poly = torch.zeros(256, 5)

        def run(level):
            return apply_rescue_counts(
                total, poly, level, design,
                occurrence_generator=torch.Generator().manual_seed(30),
                allocation_generator=torch.Generator().manual_seed(31))

        low, high = run(0.1), run(0.75)
        self.assertFalse(bool((low.injected & ~high.injected).any()))
        self.assertTrue(torch.equal(low.chosen_cell, high.chosen_cell))
        shared = low.injected
        self.assertTrue(torch.equal(
            low.polygon_increment[shared[:, design.polygon_event_index]],
            high.polygon_increment[shared[:, design.polygon_event_index]]))

    def test_log_storage_null_is_bit_exact_and_beta_endpoint_is_finite(self):
        design = build_rescue_design(tiny_events())
        total_log = torch.tensor([[12.345678, 9.876543]], dtype=torch.float32)
        # The arbitrary values need not encode consistent counts: p0=0 must
        # return before reconstructed counts are written anywhere.
        polygon_log = torch.tensor(
            [[2.345678, 3.456789, 4.567891, 5.678912, 6.789123]],
            dtype=torch.float32)
        ta, pa, _ = augment_log_counts(
            total_log, polygon_log, 0.0, design,
            occurrence_seed=40, allocation_seed=41)
        self.assertTrue(torch.equal(ta, total_log))
        self.assertTrue(torch.equal(pa, polygon_log))
        value = torch.tensor([0.0, 0.5, 1.0])
        logp = beta14_log_prob(value)
        self.assertTrue(torch.isfinite(logp[:2]).all())
        self.assertTrue(torch.isneginf(logp[-1]))

    def test_probability_has_exact_null_and_median_interpretation(self):
        p0 = torch.tensor([0.0, 0.2], dtype=torch.float64)
        score = torch.tensor([1.0, 2.0], dtype=torch.float64)
        probability = rescue_probability(p0, score)
        self.assertTrue(torch.equal(probability[0], torch.zeros(2)))
        self.assertAlmostEqual(float(probability[1, 0]), 0.2, places=12)
        self.assertAlmostEqual(float(probability[1, 1]), 1 - 0.8 ** 2,
                               places=12)


if __name__ == "__main__":
    unittest.main()

