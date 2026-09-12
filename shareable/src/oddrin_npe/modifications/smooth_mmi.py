"""Numerically safe Phase-31 smooth whole-predictor MMI activation.

The original isolated Phase-31 implementation formed ``activation * D`` for
every cell before applying the per-hazard validity mask.  Some established
design covariates are infinite at cells outside a particular hazard raster.
For an invalid/below-transition cell, the scientifically intended activation
is exactly zero, but floating-point ``0 * inf`` is NaN.

This v2 implementation defines inactive cells first and uses ``torch.where``:

``D_smooth = 0`` when the hazard is invalid or the activation is exactly zero,
and ``D_smooth = activation * D`` otherwise.

Thus it changes no valid, positive-activation value.  The all-width-zero path
delegates directly to the established Student-t simulator, retaining the exact
hard-threshold null and its RNG consumption.
"""

from __future__ import annotations

import torch

from ..simulation.robust import StudentTSimulator
from ..modifications.spatial_covariance import (
    SMOOTH_WIDTH_MAX, SmoothThresholdPrior, smooth_mmi_activation,
    smooth_threshold_bounds)


def safely_activate_whole_predictor(
        complete: torch.Tensor,
        activation: torch.Tensor,
        valid: torch.Tensor,
) -> torch.Tensor:
    """Apply a whole-predictor activation without evaluating ``0 * inf``.

    ``complete`` and ``activation`` must both be ``(B,J)``. ``valid`` is the
    fixed ``(J,)`` hazard-raster mask. Positive active cells retain the literal
    product; invalid and exactly-zero-activation cells are defined as zero.
    """

    if complete.ndim != 2 or activation.shape != complete.shape:
        raise ValueError("complete predictor and activation axes do not align")
    valid = torch.as_tensor(valid, dtype=torch.bool, device=complete.device)
    if valid.shape != (complete.shape[1],):
        raise ValueError("hazard-validity mask does not align with cells")
    if activation.device != complete.device:
        raise ValueError("activation and complete predictor must share a device")
    inactive = (~valid[None, :]) | (activation == 0)
    return torch.where(
        inactive, torch.zeros_like(complete), activation * complete)


class SmoothMMIThresholdStudentTSimulatorV2(StudentTSimulator):
    """Student-t simulator with safe smooth whole-predictor MMI gating."""

    def _simulate_event(self, i: int, theta: torch.Tensor):
        width = theta[:, 13]
        if bool(torch.all(width == 0).item()):
            # Call the established class explicitly: this is the exact hard
            # threshold/null path, independent of the superseded v1 method.
            return StudentTSimulator._simulate_event(self, i, theta[:, :13])

        event = self.events[i]
        prep = self._prep[i]
        batch = theta.shape[0]
        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        eps_event, xi = self._draw_errors(i, theta[:, :13], sigma, tau)
        vulnerability_cell = beta_cov @ prep["covs"].T
        base = vulnerability_cell + eps_event + xi

        night, first_hazard = prep["night"], prep["first_haz"]
        interaction = (night * first_hazard if self.use_legacy_interaction
                       else prep["first_haz_night"])
        vulnerability_hazard = (
            b_night[:, None] * night[None, :]
            + b_first[:, None] * first_hazard[None, :]
            + b_nf[:, None] * interaction[None, :])
        vulnerability_hazard = vulnerability_hazard + self._extra_vuln_haz(
            i, theta[:, :13])

        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        for hazard in range(event.n_haz):
            mmi, _below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            complete = (mmi[None, :] + base
                        + vulnerability_hazard[:, hazard:hazard + 1]
                        + self._extra_vuln_cell(
                            i, theta[:, :13], hazard, mmi))
            activation = smooth_mmi_activation(mmi, width)
            latent = safely_activate_whole_predictor(
                complete, activation, valid)
            probability = self._link_cdf(
                (latent - mu[:, None]) / kappa[:, None], theta[:, :13])
            probability = torch.where(valid[None, :], probability,
                                      torch.zeros_like(probability)).clamp(0, 1)
            draw = torch.distributions.Binomial(
                total_count=remaining, probs=probability,
                validate_args=False).sample()
            deaths += draw
            remaining = (remaining - draw).clamp_min(0)

        total = deaths.sum(1)
        if prep["poly_mat"] is None:
            polygon = torch.zeros(batch, 0, dtype=self.dtype,
                                  device=self.device)
        else:
            polygon = deaths @ prep["poly_mat"].T
        return total, polygon


def mechanism_metadata_v2() -> dict:
    return {
        "parameter_dimension": 14,
        "threshold_i0": 4.3,
        "transition": "compact cubic smoothstep over [I0-w,I0+w]",
        "width_prior": f"Uniform(0,{SMOOTH_WIDTH_MAX})",
        "whole_predictor_gated": True,
        "exact_null": (
            "w=0 delegates directly to the established hard-threshold "
            "Student-t event simulator"),
        "inactive_cell_rule": (
            "D_smooth=0 before CDF when hazard invalid or activation==0; "
            "otherwise D_smooth=activation*complete predictor"),
        "positive_active_cells_changed_from_v1": False,
        "supersedes": (
            "unmaterialized Phase31 smooth_mmi v1 bank that stopped before "
            "writing its first chunk due to 0*infinite-design NaN"),
    }


__all__ = [
    "SmoothMMIThresholdStudentTSimulatorV2", "SmoothThresholdPrior",
    "mechanism_metadata_v2", "safely_activate_whole_predictor",
    "smooth_threshold_bounds",
]
