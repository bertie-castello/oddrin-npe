import math

import numpy as np
import pytest
import torch

from oddrin_npe.core.data import Event
from oddrin_npe.strategies.ace_multifidelity import (
    TARGET_OBSERVATION,
    TARGET_PRIOR,
    AnchoredCostEnsemble,
    _bootstrap_loss,
    beta_validation_failures,
    beta_validation_record,
    per_event_crps,
    sample_target_batch,
    select_largest_contiguous_beta,
    structured_event_perturbation,
    target_recipe,
    uncertainty_aware_indices,
    weighted_quantiles,
)


def _event(event_id, n_poly, *, empty=()):
    n_cells = max(n_poly, 1)
    return Event(
        event_id=event_id, name=f"event-{event_id}", flag="Train",
        pop=torch.full((n_cells,), 100.0), covs=torch.zeros(n_cells, 5),
        haz_mmi=torch.full((n_cells, 1), 7.0), night=torch.zeros(1),
        first_haz=torch.zeros(1), first_haz_night=torch.zeros(1),
        exposed_idx=torch.arange(n_cells), nrow=1, ncol=n_cells,
        total_mort=0.0, poly_obs=torch.zeros(n_poly),
        poly_cell_idx=[torch.tensor([], dtype=torch.long)
                       if index in empty else torch.tensor([index])
                       for index in range(n_poly)],
        poly_empty=torch.tensor([index in empty for index in range(n_poly)]),
    )


def _brute_crps(draws, target):
    cross = (draws - target).abs().mean()
    pairs = []
    for left in range(len(draws)):
        for right in range(left + 1, len(draws)):
            pairs.append(abs(draws[left] - draws[right]))
    return cross - 0.5 * torch.stack(pairs).mean()


def test_per_event_crps_uses_all_pairs_and_excludes_empty_polygons():
    draws = torch.tensor([[[1.0, 100.0, 4.0],
                           [2.0, -100.0, 6.0],
                           [5.0, 999.0, 7.0]]])
    target = torch.tensor([[3.0, -500.0, 5.0]])
    event = torch.tensor([0, 0, 1])
    mask = torch.tensor([True, False, True])
    got = per_event_crps(
        draws, target, event, 2, polygon_mask=mask)
    expected = torch.tensor([[
        _brute_crps(draws[0, :, 0], target[0, 0]),
        _brute_crps(draws[0, :, 2], target[0, 2]),
    ]])
    assert torch.allclose(got, expected)
    perm = torch.tensor([2, 0, 1])
    assert torch.allclose(
        per_event_crps(draws[:, perm], target, event, 2, polygon_mask=mask),
        got,
    )


def test_structured_perturbation_preserves_zeros_and_event_factors():
    counts = torch.tensor([[0.0, 2.0, 4.0, 3.0]])
    totals = torch.tensor([[2.0, 7.0]])
    event_index = torch.tensor([0, 0, 1, 1])
    noise = torch.log(torch.tensor([[2.0, 0.5]]))
    poly, event = structured_event_perturbation(
        torch.log(counts + 10), torch.log(totals + 10), event_index, noise)
    got_counts = torch.exp(poly) - 10
    got_totals = torch.exp(event) - 10
    assert got_counts[0, 0].abs() < 1e-5
    assert torch.allclose(got_counts[0, 1:], torch.tensor([4.0, 2.0, 1.5]),
                          atol=1e-5)
    assert torch.allclose(got_totals, torch.tensor([[4.0, 3.5]]), atol=1e-5)


def test_target_recipe_anchor_and_deranged_prior_target():
    assert target_recipe(4) == (0, 1, 2, 2)
    pool_poly = torch.arange(12.0).reshape(4, 3) + math.log(10)
    pool_event = torch.arange(8.0).reshape(4, 2) + math.log(10)
    index = torch.arange(4)
    generator = torch.Generator().manual_seed(8)
    prior = sample_target_batch(
        pool_poly, pool_event, index, torch.ones(1, 3), torch.ones(1, 2),
        torch.tensor([0, 0, 1]), 4, generator=generator,
        forced_kind=TARGET_PRIOR, exclude_bank_index=index)
    assert torch.all(prior.bank_index != index)
    observed = sample_target_batch(
        pool_poly, pool_event, index, torch.full((1, 3), 7.0),
        torch.full((1, 2), 9.0), torch.tensor([0, 0, 1]), 4,
        generator=generator, forced_kind=TARGET_OBSERVATION,
        exclude_bank_index=index)
    assert torch.equal(observed.poly, torch.full((4, 3), 7.0))
    assert torch.equal(observed.event, torch.full((4, 2), 9.0))
    assert torch.equal(observed.bank_index, torch.full((4,), -1))


def test_native_theta_positive_cost_and_zero_residual_identity():
    events = [_event(1, 2, empty=(1,)), _event(2, 1)]
    model = AnchoredCostEnsemble(
        events, dim=12, n_members=2, d_poly=4, d_event=5, d_ctx=6,
        hidden=8, head_width=9, head_depth=1, init_seed=4)
    theta_train = torch.zeros(20, 12)
    theta_train[:, 0] = torch.linspace(0.2, 1.5, 20)
    theta_train[:, 1] = torch.linspace(0.0, 2.0, 20)
    theta_train[:, 2] = torch.linspace(9.5, 13.5, 20)
    theta_train[:, 3] = torch.linspace(0.25, 2.0, 20)
    theta_train[:, 4:] = torch.randn(20, 8) * 0.2
    model.set_theta_standardisation(theta_train)
    poly = torch.log(torch.rand(20, 3) * 10 + 10)
    event = torch.log(torch.rand(20, 2) * 10 + 10)
    model.embedding.set_standardisation(poly, event)
    model.set_label_scale(torch.rand(20, 2))
    theta = theta_train[[0, -1]]
    tokens, pooled = model._embed(poly[:1], event[:1])
    global_cost = model.member_event_costs(
        theta, (tokens[0], pooled[0]), anchored=False)
    local_cost = model.member_event_costs(
        theta, (tokens[0], pooled[0]), anchored=True)
    assert torch.equal(global_cost, local_cost)
    assert torch.isfinite(local_cost).all() and (local_cost >= 0).all()
    assert torch.allclose(
        model.native_features(theta),
        (theta - theta_train.mean(0)) / theta_train.std(0).clamp_min(1e-5))
    outside = theta.clone()
    outside[0, 0] = 0.19
    with pytest.raises(ValueError, match="outside bounded prior"):
        model.native_features(outside)


def test_uncertainty_acquisition_uses_total_member_spread():
    features = torch.arange(24.0).reshape(8, 3)
    mean = torch.zeros(8)
    sd = torch.arange(8.0)
    selected, metadata = uncertainty_aware_indices(
        mean, sd, features, 2, low_fraction=0.5,
        uncertainty_weight=2.0, n_bins=1)
    assert len(selected.unique()) == 2
    assert sd[selected].mean() > sd.mean()
    assert metadata["selected_sd_mean"] > metadata["candidate_sd_mean"]

    lower, _ = uncertainty_aware_indices(
        torch.arange(8.0), torch.ones(8), features, 2,
        low_fraction=0.25, uncertainty_weight=1.0, n_bins=1)
    assert set(lower.tolist()).issubset({0, 1})


def test_hybrid_loss_distinguishes_equal_event_mse_with_different_totals():
    labels = torch.ones(2, 2)
    cancellation = torch.tensor([[[2.0, 0.0]], [[0.0, 2.0]]])
    aligned = torch.tensor([[[2.0, 2.0]], [[0.0, 0.0]]])
    event_only_a = _bootstrap_loss(
        cancellation, labels, torch.ones(2), bootstrap=False)
    event_only_b = _bootstrap_loss(
        aligned, labels, torch.ones(2), bootstrap=False)
    assert event_only_a == event_only_b
    hybrid_a = _bootstrap_loss(
        cancellation, labels, torch.ones(2), bootstrap=False,
        total_scale=torch.tensor(1.0), total_weight=1.0)
    hybrid_b = _bootstrap_loss(
        aligned, labels, torch.ones(2), bootstrap=False,
        total_scale=torch.tensor(1.0), total_weight=1.0)
    assert hybrid_a < hybrid_b


def test_beta_gate_is_constant_invariant_and_scale_sensitive():
    truth = np.array([0.2, 0.6, 1.1, 1.9, 3.0, 4.4])
    spread = np.full_like(truth, 0.01)
    base = beta_validation_record(truth, truth, spread, 0.1)
    shifted = beta_validation_record(truth, truth + 50.0, spread, 0.1)
    assert base["beta_centered_rmse"] == pytest.approx(
        shifted["beta_centered_rmse"], abs=1e-12)
    assert not beta_validation_failures(shifted)
    scaled = beta_validation_record(truth, 2 * truth + 50.0, spread, 0.1)
    assert any("slope" in failure for failure in beta_validation_failures(scaled))

    ladder = [
        {"beta": 0.01, "gate_passed": True},
        {"beta": 0.1, "gate_passed": False},
        {"beta": 1.0, "gate_passed": True},
    ]
    assert select_largest_contiguous_beta(ladder) == 0.01
    assert select_largest_contiguous_beta([
        {"beta": 0.01, "gate_passed": False},
        {"beta": 0.1, "gate_passed": True},
    ]) is None


def test_weighted_quantiles_do_not_modify_aliased_cumulative_storage():
    theta = torch.arange(60.0).reshape(20, 3)
    weight = torch.linspace(1.0, 2.0, 20)
    quantiles = weighted_quantiles(theta, weight)
    assert quantiles.shape == (3, 3)
    assert torch.isfinite(quantiles).all()
