import unittest

import torch

from npe_oddrin.composite23 import (
    CompositeDesign, apply_composite_counts, augment_composite_log,
    build_composite_design, reporting_probability,
)
from npe_oddrin.config import LOG_OFFSET
from npe_oddrin.data import Event


def _event(name, polygons, *, n_cells=4):
    return Event(
        event_id=1 if name == "nested" else 2, name=name, flag="Train",
        pop=torch.tensor([100.0, 250.0, 150.0, 50.0])[:n_cells],
        covs=torch.zeros(n_cells, 5),
        haz_mmi=torch.tensor([[8.0], [9.0], [7.5], [8.5]])[:n_cells],
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(n_cells),
        nrow=1, ncol=n_cells, total_mort=float("nan"),
        poly_obs=torch.full((len(polygons),), torch.nan),
        poly_cell_idx=[torch.tensor(value, dtype=torch.long)
                       for value in polygons],
        poly_empty=torch.tensor([not len(value) for value in polygons]))


def tiny_events():
    # p0 is nested in p1; p2 covers the complement.  The empty polygon proves
    # that eligibility and reporting use structurally nonempty polygons.
    nested = _event("nested", ([0], [0, 1], [2, 3], []), n_cells=4)
    # A genuine partition, used for exact event/polygon conservation.
    partition = _event("partition", ([0], [1], [2]), n_cells=3)
    return [nested, partition]


def _generators(seed=10):
    return (torch.Generator().manual_seed(seed),
            torch.Generator().manual_seed(seed + 1),
            torch.Generator().manual_seed(seed + 2))


class Composite23Tests(unittest.TestCase):
    def test_design_is_outcome_blind_and_projects_common_cells(self):
        events = tiny_events()
        one = build_composite_design(events)
        events[0].total_mort = 999.0
        events[0].poly_obs = torch.tensor([9.0, 8.0, 7.0, 6.0])
        two = build_composite_design(events)
        self.assertEqual(one.digest, two.digest)
        self.assertEqual(one.eligible_rescue_event.tolist(), [True, True])
        self.assertFalse(bool(one.nonempty_polygon[3]))
        # A source in the nested child must also increment its parent.
        self.assertEqual(one.reporting_projection[0][0].tolist(), [1, 1, 0, 0])
        # The event-level rescue chooses cell 1 (highest reference
        # opportunity), which lies in the parent but not its strict child.
        self.assertEqual(one.rescue_projection[0].tolist(), [0, 1, 0, 0])
        self.assertEqual(one.reporting_projection[0][3].sum().item(), 0)

    def test_joint_null_is_bit_exact_and_consumes_no_private_rng(self):
        design = build_composite_design(tiny_events())
        total = torch.tensor([[0, 2], [7, 0]], dtype=torch.int64)
        polygon = torch.tensor([[0, 0, 0, 0, 2, 0, 0],
                                [7, 7, 0, 0, 0, 0, 0]], dtype=torch.int64)
        generators = _generators()
        before = [value.get_state().clone() for value in generators]
        result = apply_composite_counts(
            total, polygon, pi_z=0.0, pi_c=0.0,
            slopes=torch.zeros(2, 2), lam=torch.zeros(2), design=design,
            rescue_generator=generators[0], reporting_generator=generators[1],
            poisson_generator=generators[2])
        self.assertTrue(torch.equal(result.total, total))
        self.assertTrue(torch.equal(result.polygons, polygon))
        for state, generator in zip(before, generators):
            self.assertTrue(torch.equal(state, generator.get_state()))

    def test_individual_nulls_do_not_advance_inactive_streams(self):
        design = build_composite_design(tiny_events())
        total = torch.zeros(64, 2, dtype=torch.int64)
        polygon = torch.zeros(64, 7, dtype=torch.int64)
        generators = _generators(30)
        reporting_before = generators[1].get_state().clone()
        poisson_before = generators[2].get_state().clone()
        apply_composite_counts(
            total, polygon, pi_z=.8, pi_c=0.0,
            slopes=torch.zeros(64, 2), lam=torch.full((64,), 5.0),
            design=design, rescue_generator=generators[0],
            reporting_generator=generators[1],
            poisson_generator=generators[2])
        self.assertTrue(torch.equal(reporting_before, generators[1].get_state()))
        self.assertTrue(torch.equal(poisson_before, generators[2].get_state()))

        positive = torch.ones(64, 2, dtype=torch.int64)
        generators = _generators(40)
        rescue_before = generators[0].get_state().clone()
        apply_composite_counts(
            positive, polygon, pi_z=0.0, pi_c=.15,
            slopes=torch.zeros(64, 2), lam=torch.full((64,), 5.0),
            design=design, rescue_generator=generators[0],
            reporting_generator=generators[1],
            poisson_generator=generators[2])
        self.assertTrue(torch.equal(rescue_before, generators[0].get_state()))

    def test_channels_are_base_stratum_orthogonal_and_conserve_partition(self):
        design = build_composite_design(tiny_events())
        n = 2048
        # Event 0 is base zero (rescue channel only); event 1 is positive
        # (reporting channel only).  Repetition makes both random mechanisms
        # observable without assuming a particular draw.
        total = torch.column_stack((torch.zeros(n), torch.ones(n))).long()
        polygon = torch.zeros(n, 7, dtype=torch.int64)
        polygon[:, 4] = 1
        generators = _generators(50)
        result = apply_composite_counts(
            total, polygon, pi_z=.8, pi_c=.15,
            slopes=torch.zeros(n, 2), lam=torch.full((n,), 3.0),
            design=design, rescue_generator=generators[0],
            reporting_generator=generators[1],
            poisson_generator=generators[2])
        self.assertTrue(bool(result.rescued[:, 0].any()))
        self.assertFalse(bool(result.rescued[:, 1].any()))
        self.assertFalse(bool((result.reporting_source_increment[:, :4] > 0).any()))
        self.assertTrue(bool((result.reporting_source_increment[:, 4:] > 0).any()))
        # Event 1 polygons form a true partition.
        self.assertTrue(torch.equal(
            result.polygon_increment[:, 4:].sum(1),
            result.total_increment[:, 1]))
        # Common-cell projection preserves nesting for event 0.
        self.assertTrue(torch.all(
            result.polygon_increment[:, 0] <= result.polygon_increment[:, 1]))
        self.assertTrue(torch.equal(
            result.total - total, result.total_increment))

    def test_probability_exact_null_empty_zero_and_monotone(self):
        design = build_composite_design(tiny_events())
        slopes = torch.tensor([[1.0, -1.0], [1.0, -1.0]], dtype=torch.float64)
        probability = reporting_probability(
            torch.tensor([0.0, .10], dtype=torch.float64), slopes, design)
        self.assertTrue(torch.equal(probability[0], torch.zeros(7)))
        self.assertEqual(float(probability[1, 3]), 0.0)
        high = reporting_probability(
            torch.tensor([.15], dtype=torch.float64), slopes[:1], design)
        self.assertTrue(torch.all(high[0, design.nonempty_polygon]
                                  >= probability[1, design.nonempty_polygon]))

    def test_posthoc_null_arbitrary_logs_and_changed_logaddexp(self):
        design = build_composite_design(tiny_events())
        total_log = torch.tensor([[12.345678, 9.876543]], dtype=torch.float32)
        polygon_log = torch.tensor(
            [[2.345678, 3.456789, 4.567891, 5.678912,
              6.789123, 7.891234, 8.912345]], dtype=torch.float32)
        polygon_null, total_null, _ = augment_composite_log(
            polygon_log, total_log, pi_z=0.0, pi_c=0.0,
            slopes=torch.zeros(1, 2), lam=torch.zeros(1), design=design,
            rescue_seed=60, reporting_seed=61, poisson_seed=62)
        self.assertTrue(torch.equal(polygon_null, polygon_log))
        self.assertTrue(torch.equal(total_null, total_log))

        # At a float32 count boundary, changed values are formed from the
        # stored log plus the exact integer increment, never by re-logging an
        # inverted count.  Unchanged coordinates remain bit-identical.
        boundary = torch.tensor(16_777_216.0, dtype=torch.float64)
        stored = torch.log(boundary + LOG_OFFSET).to(torch.float32)
        total_log = stored.expand(1024, 2).clone()
        polygon_log = stored.expand(1024, 7).clone()
        polygon_out, total_out, result = augment_composite_log(
            polygon_log, total_log, pi_z=0.0, pi_c=.15,
            slopes=torch.zeros(1024, 2), lam=torch.zeros(1024), design=design,
            rescue_seed=70, reporting_seed=71, poisson_seed=72)
        changed = result.total_increment > 0
        self.assertTrue(bool(changed.any()))
        expected = torch.logaddexp(
            total_log.double(), result.total_increment.double().log()).float()
        self.assertTrue(torch.equal(total_out[changed], expected[changed]))
        self.assertTrue(torch.equal(total_out[~changed], total_log[~changed]))
        poly_changed = result.polygon_increment > 0
        self.assertTrue(torch.equal(polygon_out[~poly_changed],
                                    polygon_log[~poly_changed]))


if __name__ == "__main__":
    unittest.main()
