"""Invariant tests for the isolated Phase-16 mask-aware first stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import npe_oddrin.eventmask as eventmask_module
from npe_oddrin.eventmask import (
    EventMaskNPE,
    _rank_gate,
    design_only_event_folds,
    deterministic_split,
    exact_half_mask_schedule,
    load_eventmask_model,
    save_eventmask_model,
    student_bounds,
)
from npe_oddrin.flows import ParamTransform


@dataclass
class StaticEvent:
    event_id: int
    flag: str
    pop: torch.Tensor
    haz_mmi: torch.Tensor
    poly_cell_idx: list[torch.Tensor]
    poly_empty: torch.Tensor

    @property
    def n_cells(self):
        return len(self.pop)

    @property
    def n_haz(self):
        return self.haz_mmi.shape[1]

    @property
    def n_poly(self):
        return len(self.poly_cell_idx)

    @property
    def total_mort(self):
        raise AssertionError("design-only code attempted to read event total")

    @property
    def poly_obs(self):
        raise AssertionError("design-only code attempted to read polygon outcomes")


def static_events(n: int = 10) -> list[StaticEvent]:
    output = []
    for index in range(n):
        pop = torch.tensor([10., 30., 20., 40.]) * (index + 1)
        mmi = torch.tensor([
            [4.5 + .05 * index], [5.5], [6.5], [7.5 + .03 * index]])
        output.append(StaticEvent(
            event_id=1_000 + index, flag="Train", pop=pop, haz_mmi=mmi,
            poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
            poly_empty=torch.tensor([False, False])))
    return output


def test_exact_half_mask_schedule_is_deterministic_and_exact():
    first, audit_first = exact_half_mask_schedule(
        101, 10, torch.Generator().manual_seed(91))
    second, audit_second = exact_half_mask_schedule(
        101, 10, torch.Generator().manual_seed(91))
    assert torch.equal(first, second)
    assert audit_first == audit_second
    missing = (~first).sum(1)
    assert int((missing == 0).sum()) == 51
    assert int((missing == 1).sum()) == 50
    assert bool(((missing == 0) | (missing == 1)).all())


def test_design_folds_are_outcome_blind_balanced_and_deterministic():
    events = static_events(23)
    first, metadata = design_only_event_folds(events, n_folds=5, seed=44)
    second, metadata_second = design_only_event_folds(events, n_folds=5, seed=44)
    assert np.array_equal(first, second)
    assert metadata["fold_sha256"] == metadata_second["fold_sha256"]
    assert metadata["uses_outcomes"] is False
    assert max(metadata["fold_counts"]) - min(metadata["fold_counts"]) <= 1
    assert sorted(set(first.tolist())) == [0, 1, 2, 3, 4]


def test_masked_event_total_and_all_polygons_cannot_change_embedding():
    events = static_events(6)
    torch.manual_seed(7)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24).eval()
    generator = torch.Generator().manual_seed(8)
    polygon = torch.randn(7, 12, generator=generator)
    total = torch.randn(7, 6, generator=generator)
    model.embedding.set_standardisation(polygon, total)
    observed = torch.ones(1, 6, dtype=torch.bool)
    observed[:, 2] = False
    changed_polygon = polygon[:1].clone()
    changed_total = total[:1].clone()
    changed_polygon[:, 4:6] = torch.tensor([[float("nan"), float("inf")]])
    changed_total[:, 2] = float("nan")
    with torch.no_grad():
        reference = model.embedding(polygon[:1], total[:1], observed)
        changed = model.embedding(changed_polygon, changed_total, observed)
    assert torch.equal(reference, changed)


def test_full_context_does_use_the_same_event_outcomes():
    events = static_events(6)
    torch.manual_seed(9)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24).eval()
    generator = torch.Generator().manual_seed(10)
    polygon = torch.randn(7, 12, generator=generator)
    total = torch.randn(7, 6, generator=generator)
    model.embedding.set_standardisation(polygon, total)
    observed = torch.ones(1, 6, dtype=torch.bool)
    changed_total = total[:1].clone()
    changed_total[:, 2] += 2.
    with torch.no_grad():
        reference = model.embedding(polygon[:1], total[:1], observed)
        changed = model.embedding(polygon[:1], changed_total, observed)
    assert not torch.equal(reference, changed)


def test_masked_event_cannot_change_conditional_log_density():
    events = static_events(6)
    torch.manual_seed(27)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24).eval()
    generator = torch.Generator().manual_seed(28)
    polygon = torch.randn(7, 12, generator=generator)
    total = torch.randn(7, 6, generator=generator)
    model.embedding.set_standardisation(polygon, total)
    observed = torch.ones(1, 6, dtype=torch.bool)
    observed[:, 4] = False
    changed_polygon = polygon[:1].clone()
    changed_total = total[:1].clone()
    changed_polygon[:, 8:10] = torch.tensor([
        [float("nan"), -float("inf")]])
    changed_total[:, 4] = float("inf")
    theta = torch.zeros(1, 13)
    theta[:, 0] = 1.0
    theta[:, 1] = 1.0
    theta[:, 2] = 0.0
    theta[:, 3] = 1.0
    theta[:, 12] = 10.0
    with torch.no_grad():
        reference = model.log_prob(theta, polygon[:1], total[:1], observed)
        changed = model.log_prob(
            theta, changed_polygon, changed_total, observed)
    assert torch.equal(reference, changed)


def test_sampler_rejects_silent_multiple_context_discard():
    events = static_events(6)
    torch.manual_seed(29)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24).eval()
    polygon = torch.zeros(2, 12)
    total = torch.zeros(2, 6)
    observed = torch.ones(2, 6, dtype=torch.bool)
    try:
        model.sample_with_generator(
            10, polygon, total, observed,
            torch.Generator().manual_seed(30))
    except ValueError as error:
        assert "exactly one conditioning context" in str(error)
    else:
        raise AssertionError("sampler silently discarded a conditioning row")


def test_rank_gate_passes_uniform_and_rejects_collapsed_ranks():
    base = (np.arange(200, dtype=float) + 0.5) / 200.0
    uniform = np.stack([np.roll(base, 7 * column)
                        for column in range(13)], axis=1)
    scale = np.ones_like(uniform)
    prior_sd = np.ones(13)
    passed = _rank_gate(uniform, scale, prior_sd)
    assert passed["passed"] is True
    assert passed["aggregate_coverage"]["central_90"] == 0.9

    collapsed = _rank_gate(np.zeros_like(uniform), scale, prior_sd)
    assert collapsed["passed"] is False
    assert len(collapsed["hard_failures"]) >= 13


def test_checkpoint_atomic_roundtrip_is_loadable():
    events = static_events(6)
    torch.manual_seed(31)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24).eval()
    polygon = torch.zeros(1, 12)
    total = torch.zeros(1, 6)
    observed = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        expected = model.embedding(polygon, total, observed)

    original_cache = eventmask_module.CACHE_DIR
    with tempfile.TemporaryDirectory() as directory:
        eventmask_module.CACHE_DIR = Path(directory)
        try:
            path = save_eventmask_model(model, "roundtrip", {"gate": "test"})
            assert path.exists()
            assert not path.with_suffix(".pt.tmp").exists()
            loaded = load_eventmask_model(events, "roundtrip")
            with torch.no_grad():
                actual = loaded.embedding(polygon, total, observed)
            assert torch.equal(expected, actual)
        finally:
            eventmask_module.CACHE_DIR = original_cache


def test_split_is_disjoint_complete_and_deterministic():
    training, validation = deterministic_split(61_440, 0.2, 16_081_500)
    again_training, again_validation = deterministic_split(
        61_440, 0.2, 16_081_500)
    assert np.array_equal(training, again_training)
    assert np.array_equal(validation, again_validation)
    assert len(training) == 49_152
    assert len(validation) == 12_288
    assert np.intersect1d(training, validation).size == 0
    assert len(np.union1d(training, validation)) == 61_440


if __name__ == "__main__":
    # The project venv intentionally has no pytest dependency.  Keep the
    # pytest-compatible functions, but also provide a zero-dependency runner
    # whose success proves that assertions were actually executed.
    tests = sorted((name, value) for name, value in globals().items()
                   if name.startswith("test_") and callable(value))
    for name, value in tests:
        print(f"RUN {name}", flush=True)
        value()
    print(f"PASS: {len(tests)} Phase-16 invariant tests", flush=True)
