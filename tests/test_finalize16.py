"""Zero-dependency tests for the isolated one-shot Phase-16 finalizer."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP,
    marginal_compound_score,
)
from npe_oddrin.finalize16 import (
    beta_rank_weights,
    central_coverage,
    integer_counts,
    paired_event_bootstrap,
    rank_remap,
    weighted_quantile,
    weighted_randomized_pit,
)
from scripts.phase16_finalize import _reference_marginal_score


def test_identity_rank_remap_is_bit_exact_with_discrete_ties():
    value = np.array([[0, 4], [0, 3], [2, 3], [9, 1], [9, 1]], dtype=np.int64)
    assert np.array_equal(rank_remap(value, IDENTITY_BETA_MAP), value)


def test_nonidentity_rank_remap_is_monotone_in_every_stable_rank():
    generator = np.random.default_rng(5)
    value = generator.integers(0, 10, size=(101, 9), dtype=np.int64)
    output = rank_remap(value, {"a": .6, "b": 1.7})
    for column in range(value.shape[1]):
        order = np.argsort(value[:, column], kind="stable")
        assert np.all(np.diff(output[order, column]) >= 0)


def test_rank_weights_quantiles_coverage_and_tie_pit():
    value = np.arange(10)
    uniform = beta_rank_weights(10, IDENTITY_BETA_MAP)
    assert np.array_equal(uniform, np.full(10, .1))
    assert weighted_quantile(value, .5, uniform) == 4
    assert central_coverage(value, 4, uniform, (.8,))["central_80"]
    generator = np.random.default_rng(7)
    expected = np.random.default_rng(7).random() * .3
    pit = weighted_randomized_pit(
        np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7]), 0, uniform, generator)
    assert abs(pit - expected) < 1e-15


def test_integer_count_validation_rejects_fractional_values():
    assert np.array_equal(integer_counts(np.array([0., 2., 9.])), [0, 2, 9])
    try:
        integer_counts(np.array([1.5]))
    except ValueError:
        pass
    else:
        raise AssertionError("fractional count was accepted")


def test_paired_event_bootstrap_uses_selected_minus_identity():
    rows = [{"identity": {"compound": 1.}, "selected": {"compound": .8},
             "reference": {"compound": .9}}
            for _ in range(12)]
    result = paired_event_bootstrap(
        rows, {"compound": ("compound",)}, seed=9, replicates=1_000)
    metric = result["metrics"]["compound"]
    assert abs(metric["mean_selected_minus_identity"] + .2) < 1e-15
    assert metric["percentile_95_interval"][1] < 0
    reference = paired_event_bootstrap(
        rows, {"compound": ("compound",)}, seed=9, replicates=1_000,
        minuend_root="selected", subtrahend_root="reference")
    assert reference["difference_definition"] == "selected_minus_reference"
    assert abs(reference["metrics"]["compound"]["mean_difference"] + .1) < 1e-15


def test_saved_log_reference_score_matches_count_score_without_inversion():
    count = np.array([0, 0, 1, 4, 9, 100, 300], dtype=np.int64)
    observed = 7
    direct = _reference_marginal_score(np.log(count + 10), observed)
    count_score = marginal_compound_score(count, observed, IDENTITY_BETA_MAP)
    for key in ("compound", "crps", "twcrps_at_100", "brier_y_equals_zero"):
        assert abs(direct[key] - count_score[key]) < 1e-14


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items()
                   if name.startswith("test_") and callable(value))
    for name, value in tests:
        print(f"RUN {name}", flush=True)
        value()
    print(f"PASS: {len(tests)} Phase-16 finalizer tests", flush=True)
