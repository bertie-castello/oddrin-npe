"""Zero-dependency self-tests for the Phase-16 train-only Cal-PIT firewall."""

from __future__ import annotations

from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import torch

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP,
    EventLOOFirewall,
    atomic_npz,
    beta_ensemble_weights,
    event_equal_compound_score,
    fit_beta_map,
    preregistered_event_gate,
    randomized_pit,
    transformed_zero_brier,
    weighted_crps,
)
from phase16_calpit_gate import (
    FROZEN_BOOTSTRAP_REPLICATES, FROZEN_BOOTSTRAP_SEED,
    FROZEN_FORECAST_DRAWS as GATE_FORECAST_DRAWS,
    FROZEN_FORECAST_SEED as GATE_FORECAST_SEED,
    _bundle_sha256 as gate_bundle_sha256,
    _source_hashes as gate_source_hashes,
)
from phase16_loo_forecast import (
    FROZEN_FORECAST_DRAWS, FROZEN_FORECAST_SEED,
    _integer_counts, _source_bundle_sha256 as forecast_bundle_sha256,
    _source_hashes as forecast_source_hashes, _validate_score,
)


class TrackedEvent:
    def __init__(self, event_id, flag, total, polygon, forbidden=False):
        self.event_id, self.flag = event_id, flag
        self._total, self._polygon = total, torch.tensor(polygon)
        self.poly_cell_idx = [torch.tensor([0])] * len(polygon)
        self.reads = []
        self.forbidden = forbidden

    @property
    def total_mort(self):
        if self.forbidden:
            raise AssertionError("test total was accessed")
        self.reads.append("total")
        return self._total

    @property
    def poly_obs(self):
        if self.forbidden:
            raise AssertionError("test polygons were accessed")
        self.reads.append("polygon")
        return self._polygon


def test_firewall_locks_heldout_label_until_verified_atomic_forecast():
    events = [TrackedEvent(1, "Train", 2, [0, 1]),
              TrackedEvent(2, "Train", 3, [2]),
              TrackedEvent(3, "Test", 99, [99], forbidden=True)]
    firewall = EventLOOFirewall(events)
    firewall.begin(0)
    polygon, total, observed = firewall.build_context()
    assert events[0].reads == []
    assert events[1].reads == ["total", "polygon"]
    assert events[2].reads == []
    assert observed.tolist() == [False, True]
    assert len(polygon) == 3 and len(total) == 2
    try:
        firewall.release_heldout_label()
    except RuntimeError:
        pass
    else:
        raise AssertionError("firewall released label before forecast persistence")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "event.npz"
        atomic_npz(
            path, heldout_train_local=np.int64(0), event_id=np.int64(1),
            checkpoint_sha256=np.asarray("hash"), forecast_complete=np.bool_(True))
        firewall.accept_persisted_forecast(
            path, expected_event_id=1, expected_checkpoint_sha256="hash")
        total_y, polygon_y, audit = firewall.release_heldout_label()
    assert events[0].reads == ["total", "polygon"]
    assert total_y == 2 and polygon_y.tolist() == [0, 1]
    assert audit["forecast_persisted_before_heldout_numeric_field_reference"]


def test_randomized_pit_uses_integer_tie_block():
    generator = np.random.default_rng(55)
    expected_uniform = np.random.default_rng(55).random()
    value = randomized_pit(np.array([0, 0, 1]), 0, generator)[0]
    assert abs(value - expected_uniform * 3 / 4) < 1e-15


def test_randomized_pit_rejects_nonfinite_values():
    try:
        randomized_pit(np.array([0., np.nan]), 0, np.random.default_rng(1))
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite predictive value passed PIT validation")


def test_weighted_crps_matches_brute_force_definition():
    x = np.array([1., 4., 2.])
    w = np.array([.2, .5, .3])
    observed = 3.
    brute = np.sum(w * np.abs(x - observed)) - 0.5 * np.sum(
        w[:, None] * w[None, :] * np.abs(x[:, None] - x[None, :]))
    assert abs(weighted_crps(x, observed, w) - brute) < 1e-12


def test_identity_beta_map_produces_uniform_ensemble_weights():
    weight = beta_ensemble_weights(101, IDENTITY_BETA_MAP)
    assert np.allclose(weight, np.full(101, 1 / 101), atol=1e-14)


def test_beta_map_direction_and_tie_mass_match_g_equals_h_of_f():
    # H(u)=u^2.  Two zero draws out of four imply calibrated P(Y=0)=H(.5)=.25,
    # and the same tie mass is obtained by summing the first two rank weights.
    mapping = {"a": 2.0, "b": 1.0}
    weight = beta_ensemble_weights(4, mapping)
    assert abs(weight[:2].sum() - .25) < 1e-15
    brier = transformed_zero_brier(np.array([0, 0, 5, 5]), 0, mapping)
    assert abs(brier - (.25 - 1) ** 2) < 1e-15


def test_raw_count_path_preserves_large_float32_integer_outputs():
    raw = np.array([0, 100_000, 1_000_000, 10_000_008], dtype=np.float32)
    recovered = _integer_counts(raw)
    assert np.array_equal(recovered, raw.astype(np.int64))


def test_forecast_and_gate_agree_on_source_bundle_identity():
    forecast_sources = forecast_source_hashes()
    gate_sources = gate_source_hashes()
    assert {key: value for key, value in gate_sources.items()
            if key != "gate_sha256"} == forecast_sources
    assert gate_bundle_sha256(gate_sources) == \
        forecast_bundle_sha256(forecast_sources)


def test_bounded_beta_fit_contains_identity_and_respects_bounds():
    pits = (np.arange(1, 101) - .5) / 100
    fitted = fit_beta_map(pits)
    assert .25 <= fitted["a"] <= 4 and .25 <= fitted["b"] <= 4
    assert abs(fitted["a"] - 1) < .1 and abs(fitted["b"] - 1) < .1


def test_preregistered_score_has_exact_blocks_and_structural_polygon_mask():
    total = np.array([0, 0, 1, 120])
    polygon = np.array([[0, 999], [0, 999], [1, 999], [120, 999]])
    score = event_equal_compound_score(
        total, polygon, 0, np.array([0, 999]),
        total_mapping=IDENTITY_BETA_MAP, polygon_mapping=IDENTITY_BETA_MAP,
        polygon_keep=np.array([True, False]))
    assert score["marginal_score"] == "CRPS + twCRPS@100 + 0.25*Brier(Y=0)"
    assert score["twcrps_threshold_count"] == 100
    assert score["n_scored_polygons"] == 1
    expected = .5 * score["total_component"]["compound"] \
        + .5 * score["mean_polygon_component"]["compound"]
    assert abs(score["compound"] - expected) < 1e-15
    try:
        event_equal_compound_score(
            total, polygon, 0, np.array([0, 999]),
            total_mapping=IDENTITY_BETA_MAP,
            polygon_mapping=IDENTITY_BETA_MAP,
            polygon_keep=np.array([True]))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong-length polygon mask was accepted")


def test_resume_score_is_recomputed_from_released_label_and_seed():
    total_predictive = np.array([0, 1, 2, 2], dtype=np.int64)
    polygon_predictive = np.array(
        [[0, 1], [1, 0], [2, 1], [2, 0]], dtype=np.int64)
    total_observed = 1
    polygon_observed = np.array([1, 0], dtype=np.int64)
    keep = np.array([True, True])
    seed = 991
    generator = np.random.default_rng(seed)
    total_pit = randomized_pit(total_predictive, total_observed, generator)
    polygon_pit = randomized_pit(
        polygon_predictive, polygon_observed, generator)
    identity = event_equal_compound_score(
        total_predictive, polygon_predictive, total_observed,
        polygon_observed, total_mapping=IDENTITY_BETA_MAP,
        polygon_mapping=IDENTITY_BETA_MAP, polygon_keep=keep)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "score.npz"

        def write(observed):
            atomic_npz(
                path, heldout_train_local=np.int64(0), event_id=np.int64(7),
                fold=np.int64(2), checkpoint_sha256=np.asarray("checkpoint"),
                forecast_sha256=np.asarray("forecast"),
                stage2_source_bundle_sha256=np.asarray("bundle"),
                pit_seed=np.int64(seed),
                total_observed_count=np.asarray(total_observed),
                polygon_observed_count=observed, polygon_keep=keep,
                total_pit=total_pit, polygon_pit=polygon_pit,
                identity_compound_crps=np.asarray(identity["compound"]),
                identity_total_block=np.asarray(
                    identity["total_component"]["compound"]),
                identity_polygon_block=np.asarray(
                    identity["mean_polygon_component"]["compound"]),
                forecast_persisted_before_label_read=np.bool_(True),
                test_outcome_fields_referenced=np.bool_(False))

        write(polygon_observed)
        keyword = dict(
            local=0, event_id=7, fold=2, checkpoint_sha="checkpoint",
            forecast_sha="forecast", pit_seed=seed, polygon_count=2,
            source_bundle_sha="bundle",
            expected_total_observed=total_observed,
            expected_polygon_observed=polygon_observed,
            expected_polygon_keep=keep, total_predictive=total_predictive,
            polygon_predictive=polygon_predictive)
        _validate_score(path, **keyword)
        write(np.array([0, 0], dtype=np.int64))
        try:
            _validate_score(path, **keyword)
        except RuntimeError:
            pass
        else:
            raise AssertionError("resume trusted a wrong stored held-out label")


def _gate_row(beta_polygon_brier=.1):
    identity_total = {"compound": 2.05, "crps": 1., "twcrps_at_100": 1.,
                      "brier_y_equals_zero": .2}
    identity_polygon = dict(identity_total)
    beta_total = {"compound": 1.825, "crps": .9, "twcrps_at_100": .9,
                  "brier_y_equals_zero": .1}
    beta_polygon = {"compound": .9 + .9 + .25 * beta_polygon_brier,
                    "crps": .9, "twcrps_at_100": .9,
                    "brier_y_equals_zero": beta_polygon_brier}
    return {"identity": {"total_component": identity_total,
                         "mean_polygon_component": identity_polygon},
            "crossfit_beta": {"total_component": beta_total,
                              "mean_polygon_component": beta_polygon}}


def test_exact_paired_event_gate_selects_only_when_every_condition_passes():
    assert FROZEN_BOOTSTRAP_SEED == 260_815
    assert FROZEN_BOOTSTRAP_REPLICATES == 10_000
    assert FROZEN_FORECAST_SEED == GATE_FORECAST_SEED == 16_160
    assert FROZEN_FORECAST_DRAWS == GATE_FORECAST_DRAWS == 2_000
    passing = preregistered_event_gate(
        [_gate_row() for _ in range(12)], bootstrap_replicates=1_000)
    assert passing["beta_selected"]
    assert all(passing["selection_conditions"].values())
    # Equal polygon zero-Brier violates the explicitly strict condition even
    # though CRPS/twCRPS and both bootstrap blocks still improve.
    fallback = preregistered_event_gate(
        [_gate_row(beta_polygon_brier=.2) for _ in range(12)],
        bootstrap_replicates=1_000)
    assert not fallback["beta_selected"]
    assert not fallback["selection_conditions"][
        "point_polygon_zero_brier_strictly_lower"]


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items()
                   if name.startswith("test_") and callable(value))
    for name, value in tests:
        print(f"RUN {name}", flush=True)
        value()
    print(f"PASS: {len(tests)} Phase-16 Cal-PIT tests", flush=True)
