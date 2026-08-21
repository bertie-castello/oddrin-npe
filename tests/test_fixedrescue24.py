"""CPU invariants for the isolated fixed-p0 Phase24 pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from npe_oddrin.calpit import atomic_npz
from npe_oddrin.data import Event
from npe_oddrin.fixedrescue24 import (
    P0_GRID, P0_GRID_ARRAY, AllCandidateLOOFirewall,
    KnownP0EventMaskNPE, expand_log_bank_grid, expanded_split_indices,
    fixed_grid_max_t_gate, load_known_p0_model, rescue_raw_counts,
    save_known_p0_model,
)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.eventmask import student_bounds
from npe_oddrin.rescue18 import build_rescue_design


def _event(index: int, *, total=float("nan"), observed=None):
    n_cells = 4
    polygons = ([0, 1], [2, 3])
    if observed is None:
        observed = [float("nan"), float("nan")]
    return Event(
        event_id=100 + index, name=f"synthetic_{index}", flag="Train",
        pop=torch.tensor([100., 200., 150., 50.]) * (index + 1),
        covs=torch.zeros(n_cells, 5),
        haz_mmi=torch.tensor([[5.], [6.], [7.], [8.]]),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(n_cells),
        nrow=1, ncol=n_cells, total_mort=total,
        poly_obs=torch.tensor(observed, dtype=torch.float32),
        poly_cell_idx=[torch.tensor(value) for value in polygons],
        poly_empty=torch.tensor([False, False]))


def _events(n=6):
    return [_event(index) for index in range(n)]


def test_known_p0_is_context_not_theta_and_mask_invariance_holds():
    events = _events()
    torch.manual_seed(1)
    model = KnownP0EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=17, n_layers=2, n_bins=4, hidden=24).eval()
    polygon = torch.randn(8, 12, generator=torch.Generator().manual_seed(2))
    total = torch.randn(8, 6, generator=torch.Generator().manual_seed(3))
    grid = torch.tensor(P0_GRID).repeat_interleave(2)
    model.embedding.set_standardisation(polygon, total, grid)
    observed = torch.ones(1, 6, dtype=torch.bool)
    observed[:, 3] = False
    changed_polygon, changed_total = polygon[:1].clone(), total[:1].clone()
    changed_polygon[:, 6:8] = torch.tensor([[float("nan"), float("inf")]])
    changed_total[:, 3] = float("nan")
    with torch.no_grad():
        reference = model.embedding(polygon[:1], total[:1], observed, .10)
        masked_change = model.embedding(
            changed_polygon, changed_total, observed, .10)
        p0_change = model.embedding(polygon[:1], total[:1], observed, .20)
    try:
        model.embedding(polygon[:1], total[:1], observed, .15)
    except ValueError:
        pass
    else:
        raise AssertionError("off-grid known p0 was accepted")
    assert model.flow.dim == 13
    assert reference.shape == (1, 17)
    assert torch.equal(reference, masked_change)
    assert not torch.equal(reference, p0_change)


def test_grid_bank_expansion_is_bit_exact_and_base_split_precedes_expansion():
    events = _events()
    design = build_rescue_design(events, "Train")
    rows = 512
    theta = torch.zeros(rows, 13)
    total_count = torch.zeros(rows, 6, dtype=torch.float32)
    polygon_count = torch.zeros(rows, 12, dtype=torch.float32)
    # Untouched high values exceed exact float32 integer resolution.  Their
    # stored logs, not inverse-rounded counts, are the identity to preserve.
    total_count[:, 1] = 16_777_216
    polygon_count[:, 2:4] = 16_777_216
    total_log = torch.log(total_count + 10)
    polygon_log = torch.log(polygon_count + 10)
    expanded = expand_log_bank_grid(
        theta, polygon_log, total_log, design,
        occurrence_seed=4, allocation_seed=5)
    assert expanded.total.shape == (rows * len(P0_GRID), 6)
    assert expanded.polygon.shape == (rows * len(P0_GRID), 12)
    assert torch.equal(expanded.total[:rows], total_log)
    assert torch.equal(expanded.polygon[:rows], polygon_log)
    for grid_index in range(len(P0_GRID)):
        block = expanded.total[grid_index * rows:(grid_index + 1) * rows]
        assert torch.equal(block[:, 1], total_log[:, 1])
    injected = expanded.injected.reshape(len(P0_GRID), rows, 6)
    assert not bool((injected[:-1] & ~injected[1:]).any())
    assert expanded.audit["untouched_storage_bit_exact"] is True

    base_training = np.arange(400, dtype=np.int64)
    base_validation = np.arange(400, rows, dtype=np.int64)
    training, validation, audit = expanded_split_indices(
        rows, base_training, base_validation)
    assert np.intersect1d(training, validation).size == 0
    assert len(np.union1d(training, validation)) == rows * len(P0_GRID)
    for base in range(rows):
        replicas = base + rows * np.arange(len(P0_GRID))
        assert np.all(np.isin(replicas, training)) \
            or np.all(np.isin(replicas, validation))
    assert audit["split_frozen_on_base_rows_before_grid_expansion"] is True


def test_raw_rescue_uses_int64_across_float32_boundary_and_conserves():
    design = build_rescue_design([_event(0)], "Train")
    total = np.array([0, 16_777_216], dtype=np.int64)
    polygon = np.array([[0, 0], [16_777_216, 0]], dtype=np.int64)
    rescued_total, rescued_polygon, audit = rescue_raw_counts(
        total, polygon, .20, design,
        occurrence_seed=1, allocation_seed=7)
    assert rescued_total.dtype == np.int64
    assert rescued_polygon.dtype == np.int64
    assert rescued_total[0, 0] == 1
    assert rescued_total[1, 0] == 16_777_216
    assert rescued_polygon[1, 0] == 16_777_216
    assert rescued_polygon[0].sum() == 1
    assert audit["raw_counts_int64_before_addition"] is True
    try:
        rescue_raw_counts(
            total, polygon, .15, design,
            occurrence_seed=6, allocation_seed=7)
    except ValueError:
        pass
    else:
        raise AssertionError("off-grid rescue p0 was accepted")


def _forecast_artifact(path: Path, *, complete: np.ndarray):
    atomic_npz(
        path, heldout_train_local=np.int64(0), event_id=np.int64(10),
        checkpoint_sha256=np.asarray("checkpoint"),
        forecast_complete=np.bool_(True), p0_grid=P0_GRID_ARRAY,
        candidate_complete=complete,
        total_predictive_count=np.zeros(
            (len(P0_GRID), 5), dtype=np.int64),
        polygon_predictive_count=np.zeros(
            (len(P0_GRID), 5, 2), dtype=np.int64),
        stage2_source_bundle_sha256=np.asarray("bundle"))


def test_all_candidate_firewall_denies_partial_grid_before_label_release():
    class GuardEvent:
        def __init__(self, event_id, flag, total, polygon):
            self.event_id, self.flag = event_id, flag
            self.total_mort = total
            self.poly_obs = torch.tensor(polygon, dtype=torch.float32)
            self.poly_cell_idx = [torch.tensor([0])] * len(polygon)

    events = [GuardEvent(10, "Train", 3, [1, 2]),
              GuardEvent(11, "Train", 4, [0]),
              GuardEvent(12, "Test", 999_999, [999_999])]
    firewall = AllCandidateLOOFirewall(events)
    firewall.begin(0)
    firewall.build_context()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "forecast.npz"
        _forecast_artifact(
            path, complete=np.array([True, True, True, False]))
        denied = False
        try:
            firewall.accept_all_candidates(
                path, expected_event_id=10,
                expected_checkpoint_sha256="checkpoint", draws=5,
                polygon_count=2, expected_source_bundle_sha256="bundle")
        except RuntimeError:
            denied = True
        assert denied
        try:
            firewall.release_heldout_label()
        except RuntimeError:
            pass
        else:
            raise AssertionError("partial candidate grid unlocked heldout label")
        _forecast_artifact(path, complete=np.ones(4, dtype=bool))
        accepted = firewall.accept_all_candidates(
            path, expected_event_id=10,
            expected_checkpoint_sha256="checkpoint", draws=5,
            polygon_count=2, expected_source_bundle_sha256="bundle")
        total, polygon, audit = firewall.release_heldout_label()
    assert accepted["all_candidates_persisted"] is True
    assert total == 3 and polygon.tolist() == [1, 2]
    assert audit[
        "forecast_persisted_before_heldout_numeric_field_reference"] is True
    assert events[-1].total_mort == 999_999


def _score(value: float) -> dict:
    component = {
        "compound": value, "crps": value,
        "twcrps_at_100": value, "brier_y_equals_zero": value,
    }
    return {"total_component": dict(component),
            "mean_polygon_component": dict(component)}


def test_max_t_gate_selects_smallest_passing_candidate_and_falls_back():
    passing_rows = []
    for event in range(40):
        jitter = .001 * ((event % 5) - 2)
        passing_rows.append({
            "scores": [_score(1.0 + jitter), _score(.75 + jitter),
                       _score(.70 + jitter), _score(.65 + jitter)],
            "established_reference": _score(1.0 + jitter),
        })
    gate = fixed_grid_max_t_gate(
        passing_rows, bootstrap_seed=8, bootstrap_replicates=2_000)
    assert gate["positive_rescue_selected"] is True
    assert gate["selected_p0"] == .05
    assert gate["simultaneous_bootstrap"][
        "paired_across_candidates_references_and_blocks"] is True

    failing_rows = [{
        "scores": [_score(1.0), _score(1.1), _score(1.2), _score(1.3)],
        "established_reference": _score(1.0),
    } for _ in range(40)]
    fallback = fixed_grid_max_t_gate(
        failing_rows, bootstrap_seed=9, bootstrap_replicates=2_000)
    assert fallback["positive_rescue_selected"] is False
    assert fallback["selected_p0"] == 0.0
    assert fallback["identity_fallback"] is True


def test_known_p0_checkpoint_roundtrip():
    events = _events()
    torch.manual_seed(10)
    model = KnownP0EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=17, n_layers=2, n_bins=4, hidden=24).eval()
    polygon = torch.zeros(8, 12)
    total = torch.zeros(8, 6)
    p0 = torch.tensor(P0_GRID).repeat_interleave(2)
    model.embedding.set_standardisation(polygon, total, p0)
    observed = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        expected = model.embedding(polygon[:1], total[:1], observed, .10)
    with tempfile.TemporaryDirectory() as directory:
        path = save_known_p0_model(
            model, Path(directory) / "model.pt", {"test": True})
        loaded = load_known_p0_model(events, path)
        with torch.no_grad():
            actual = loaded.embedding(
                polygon[:1], total[:1], observed, .10)
    assert torch.equal(expected, actual)


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items()
                   if name.startswith("test_") and callable(value))
    for name, value in tests:
        print(f"RUN {name}", flush=True)
        value()
    print(f"PASS: {len(tests)} Phase24 fixed-rescue invariant tests",
          flush=True)
