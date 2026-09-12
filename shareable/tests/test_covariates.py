"""Regression tests for zero coefficients with limiting covariate values."""

from __future__ import annotations

import torch

from oddrin_npe.simulation.mortality import covariate_linear_predictor


def test_zero_coefficient_removes_infinite_covariate_without_nan():
    covariates = torch.tensor([
        [-torch.inf, 3.0],
        [1.0, 4.0],
    ])
    beta = torch.tensor([
        [0.0, 2.0],
        [1.0, 2.0],
        [0.0, 0.0],
    ])

    actual = covariate_linear_predictor(beta, covariates)

    assert torch.equal(actual[0], torch.tensor([6.0, 8.0]))
    assert torch.isneginf(actual[1, 0])
    assert actual[1, 1].item() == 9.0
    assert torch.equal(actual[2], torch.zeros(2))
    assert not torch.isnan(actual).any()


def test_standard_normal_link_accepts_infinite_limits():
    z = torch.tensor([-torch.inf, 0.0, torch.inf])
    assert torch.equal(torch.special.ndtr(z), torch.tensor([0.0, 0.5, 1.0]))
