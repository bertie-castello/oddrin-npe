"""Mechanism diagnostics for the failed 612-dimensional direct-count RNPE.

This script is deliberately read-only with respect to trained models and
scientific outputs.  It distinguishes four questions which the original HMC
check conflated:

1. Can the diagonal-mass HMC kernel handle a *known*, smooth target with the
   event/polygon correlations found in the real bank?
2. Does the trained marginal flow actually Gaussianise held bank draws?
3. How dense/ill-conditioned is the trained flow Jacobian at the observation?
4. In a short production-target probe, are divergences concentrated in chains
   with anomalous adapted steps/masses, and do accepted mode-jump sweeps cause
   net spike/slab-responsibility changes?

No flag map or robust posterior is written.  The optional production probe is
still MCMC and therefore belongs on CUDA.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from torch import nn

from _phase5 import Setup
from phase6_rnpe_direct import dequantise_counts
from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.rnpe import (MarginalFlow, SpikeSlabDenoiser, ess,
                             split_rhat)


class LinearGaussianFlow(nn.Module):
    """Known N(0, LL') prior with 2x2 correlated blocks.

    The posterior is analytic when rho0 is effectively zero, but the sampler
    still sees the real base-space HMC implementation and its mass adaptation.
    """

    def __init__(self, dim: int, correlation: float):
        super().__init__()
        if dim % 2:
            raise ValueError("linear control dimension must be even")
        root = math.sqrt(1.0 - correlation * correlation)
        L = torch.eye(dim)
        for k in range(0, dim, 2):
            L[k:k + 2, k:k + 2] = torch.tensor(
                [[1.0, 0.0], [correlation, root]])
        self.dim = dim
        self.register_buffer("L", L)
        self.register_buffer("Linv", torch.linalg.inv(L))
        self.register_buffer("logdet", torch.linalg.slogdet(L).logabsdet)
        # run_hmc uses parameters to discover the flow's current device.
        self._device_marker = nn.Parameter(torch.zeros(()), requires_grad=False)

    def push_grad(self, u):
        return u @ self.L.T + 0.0 * self._device_marker

    def push(self, u):
        return self.push_grad(u)

    def to_base_s(self, s):
        return s @ self.Linv.T

    def log_prob_s(self, s):
        u = self.to_base_s(s)
        return (-0.5 * (u.square() + math.log(2 * math.pi)).sum(-1)
                - self.logdet)


class PureGaussianDenoiser(SpikeSlabDenoiser):
    """Exact Gaussian observation model for the HMC geometry control.

    A tiny non-zero ``rho0`` is *not* a pure-spike target: sufficiently far
    into the tails, even a 1e-9-weighted Cauchy dominates a narrow Gaussian.
    That creates separate basins and silently turns a metric test into a
    mode-switching test.  This subclass removes the slab algebraically, so the
    target used below is one known multivariate Gaussian everywhere.
    """

    def log_lik_marginal(self, s, spike_sd):
        r = (self.y - s) / spike_sd
        return (-0.5 * r.square() - math.log(spike_sd)
                - 0.5 * math.log(2 * math.pi)).sum(-1)

    def z_prob_given_s(self, s, spike_sd):
        return torch.zeros_like(s)


def quantiles(x, probs=(0.0, 0.1, 0.5, 0.9, 1.0)):
    x = torch.as_tensor(x, dtype=torch.float64).flatten().cpu()
    p = torch.tensor(probs, dtype=torch.float64)
    return [float(v) for v in torch.quantile(x, p)]


def analytic_controls(device: str) -> dict:
    print("\n=== analytic correlated-Gaussian controls ===", flush=True)
    rows = []
    # The first three rows reproduce the historical diagonal-metric failure.
    # The final row is the acceptance gate for the repair: it differs only in
    # using a pooled dense metric and therefore has to recover the known
    # posterior even at correlation 0.999.
    cases = ((0.0, "diagonal"),
             (0.95, "diagonal"),
             (0.999, "diagonal"),
             (0.999, "shared_diagonal"),
             (0.999, "dense"))
    for correlation, mass_matrix in cases:
        dim = 80
        torch.manual_seed(12)
        flow = LinearGaussianFlow(dim, correlation)
        y = torch.randn(dim) * 0.5
        den = PureGaussianDenoiser(flow, y, rho0=0.5, spike_sd=0.05,
                                   slab_scale=1.0)
        started = time.time()
        out = den.run_hmc(
            n_draws=800, warmup=600, chains=16, n_leapfrog=24,
            spike_sd_init=0.3, n_flip=0, seed=4, device=device,
            mass_matrix=mass_matrix, verbose=False)
        rh = split_rhat(out["s_chains"])
        es = ess(out["s_chains"])

        Sigma = flow.L.cpu() @ flow.L.cpu().T
        precision = torch.linalg.inv(Sigma) + torch.eye(dim) / 0.05 ** 2
        post_cov = torch.linalg.inv(precision)
        post_mean = post_cov @ (y / 0.05 ** 2)
        mean_error = float((out["s"].mean(0) - post_mean).abs().max())
        if mass_matrix == "dense":
            metric_scale = torch.linalg.eigvalsh(out["inv_mass"])
        else:
            metric_scale = out["inv_mass"]
        row = {
            "correlation": correlation,
            "mass_matrix": mass_matrix,
            "seconds": time.time() - started,
            "rhat_max": float(rh.max()),
            "ess_min": float(es.min()),
            "divergences": int(out["divergences"].sum()),
            "step_mean": float(out["step"].mean()),
            "posterior_mean_max_error": mean_error,
            "inv_mass_scale_min": float(metric_scale.min()),
            "inv_mass_scale_max": float(metric_scale.max()),
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    return {"pure_gaussian_geometry": rows,
            "correlated_mixture": correlated_mixture_control(device),
            "conditional_mixture": conditional_mixture_control(device),
            "event_block_mixture": event_block_mixture_control(device),
            "sparse_event_assignment": sparse_event_assignment_control(device),
            "full_event_assignment": sparse_event_assignment_control(
                device, full=True),
            "evidence_weighted_full_event_assignment": (
                sparse_event_assignment_control(
                    device, full=True, weighting="gaussian_evidence")),
            "pair_block_mixture": pair_block_mixture_control(device),
            "evidence_weighted_pair_block": pair_block_mixture_control(
                device, weighting="gaussian_evidence")}


def correlated_mixture_control(device: str) -> dict:
    """Near-singular spike/slab target checked against exact 2-D quadrature.

    The linear flow factorises into correlated two-coordinate blocks, so each
    block can be integrated on a dense grid even though the full 20-D target
    has many spike/slab configurations.  This is the tractable analogue of the
    production failure and the acceptance gate for multi-candidate i-SIR.
    """
    print("\n=== exact correlated spike/slab mode-switching control ===",
          flush=True)
    dim, correlation = 20, 0.999
    rho0, spike_sd, slab_scale = 1e-9, 0.05, 1.0
    torch.manual_seed(12)
    y = torch.randn(dim) * 0.5
    root = math.sqrt(1 - correlation * correlation)
    grid = torch.linspace(-8, 8, 801, dtype=torch.float64)
    u0, u1 = torch.meshgrid(grid, grid, indexing="ij")
    s0, s1 = u0, correlation * u0 + root * u1
    log_prior = -0.5 * (u0.square() + u1.square())
    ref_mean, ref_z = [], []
    for k in range(0, dim, 2):
        log_lik, z_cond = [], []
        for j, s in enumerate((s0, s1)):
            residual = y[k + j].double() - s
            a = (-0.5 * (residual / spike_sd).square()
                 - math.log(spike_sd) - 0.5 * math.log(2 * math.pi)
                 + math.log1p(-rho0))
            b = (-torch.log1p((residual / slab_scale).square())
                 - math.log(math.pi * slab_scale) + math.log(rho0))
            log_lik.append(torch.logaddexp(a, b))
            z_cond.append(torch.sigmoid(b - a))
        weight = torch.softmax(
            (log_prior + log_lik[0] + log_lik[1]).flatten(), 0
        ).reshape_as(log_prior)
        ref_mean.extend([float((weight * s0).sum()),
                         float((weight * s1).sum())])
        ref_z.extend([float((weight * z_cond[0]).sum()),
                      float((weight * z_cond[1]).sum())])

    partner = torch.arange(dim).reshape(-1, 2)[:, [1, 0]].reshape(-1)
    flip_corr = torch.full((dim,), correlation)
    den = SpikeSlabDenoiser(
        LinearGaussianFlow(dim, correlation), y, rho0=rho0,
        spike_sd=spike_sd, slab_scale=slab_scale)
    started = time.time()
    out = den.run_hmc(
        n_draws=800, warmup=600, chains=16, n_leapfrog=16,
        n_flip=10, flip_partner=partner, flip_corr=flip_corr,
        flip_candidates=8, mass_matrix="diagonal", seed=4,
        device=device, verbose=False)
    got_mean = out["s"].mean(0)
    got_z = out["z_prob"]
    report = {
        "correlation": correlation,
        "dim": dim,
        "rho0": rho0,
        "flip_candidates": 8,
        "seconds": time.time() - started,
        "rhat_max": float(split_rhat(out["s_chains"]).max()),
        "ess_min": float(ess(out["s_chains"]).min()),
        "divergences": int(out["divergences"].sum()),
        "posterior_mean_max_error": float(
            (got_mean - torch.tensor(ref_mean)).abs().max()),
        "z_probability_max_error": float(
            (got_z - torch.tensor(ref_z)).abs().max()),
        "z_probability_max_reference": max(ref_z),
        "flip_selection_rate": out["flip_accept"],
    }
    report["passed"] = bool(
        report["rhat_max"] < 1.01
        and report["ess_min"] > 400
        and report["divergences"] == 0
        and report["posterior_mean_max_error"] < 0.02
        and report["z_probability_max_error"] < 0.02)
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def _gaussian_conditional_mixture_control(device: str,
                                          event_block: bool = False,
                                          pair_block: bool = False,
                                          pair_weighting: str = "uniform") -> dict:
    """Check Gaussian full-conditional i-SIR kernels by 2-D quadrature.

    This exercises the state-dependent proposal used by the repaired direct
    sampler.  The learned-flow target still appears in every importance
    weight; here the prior is a known correlated Gaussian so its exact
    posterior mean and RNPE responsibility are independently integrable.
    """
    if event_block and pair_block:
        raise ValueError("choose either the event-block or pair-block control")
    kernel = ("event-block" if event_block else
              f"pair-block/{pair_weighting}" if pair_block else
              "one-coordinate")
    print(f"\n=== exact Gaussian-conditional {kernel} control ===", flush=True)
    correlation, rho0, spike_sd = 0.95, 0.1, 0.05
    y = torch.tensor([0.55, -0.25])
    flow = LinearGaussianFlow(2, correlation)
    den = SpikeSlabDenoiser(flow, y, rho0=rho0, spike_sd=spike_sd,
                            slab_scale=1.0)

    grid = torch.linspace(-6, 6, 1001, dtype=torch.float64)
    s0, s1 = torch.meshgrid(grid, grid, indexing="ij")
    points = torch.stack([s0.flatten(), s1.flatten()], 1)
    with torch.no_grad():
        logp = (flow.log_prob_s(points.float()).double()
                + den.log_lik_marginal(points.float(), spike_sd).double())
        weight = torch.softmax(logp, 0)
        reference_mean = (weight[:, None] * points).sum(0)
        reference_z = (weight[:, None]
                       * den.z_prob_given_s(points.float(), spike_sd).double()
                       ).sum(0)

    covariance = flow.L @ flow.L.T
    precision = torch.linalg.inv(covariance)
    started = time.time()
    kernel_args = ({
        "n_flip": 0,
        "event_flip_sweeps": 1,
        "event_flip_candidates": 8,
        "event_flip_blocks": [torch.tensor([0, 1])],
        "event_assignment_max_slab": 2,
    } if event_block else {
        "n_flip": 0,
        "pair_flip_sweeps": 1,
        "pair_flip_candidates": 8,
        "pair_flip_blocks": [torch.tensor([0, 1])],
        "pair_assignment_weighting": pair_weighting,
    } if pair_block else {
        "n_flip": 2,
        "flip_candidates": 8,
    })
    out = den.run_hmc(
        n_draws=1000, warmup=600, chains=16, n_leapfrog=16,
        flip_precision=precision, flip_block=1,
        mass_matrix="shared_diagonal",
        seed=(95 if pair_block else 93 if event_block else 91),
        device=device, verbose=False,
        **kernel_args)
    report = {
        "correlation": correlation,
        "dim": 2,
        "rho0": rho0,
        "flip_candidates": 8,
        "kernel": kernel,
        "seconds": time.time() - started,
        "rhat_max": float(split_rhat(out["s_chains"]).max()),
        "ess_min": float(ess(out["s_chains"]).min()),
        "divergences": int(out["divergences"].sum()),
        "posterior_mean_max_error": float(
            (out["s"].mean(0) - reference_mean).abs().max()),
        "z_probability_max_error": float(
            (out["z_prob"] - reference_z).abs().max()),
        "flip_selection_rate": (out["event_flip_accept"] if event_block else
                                out["pair_flip_accept"] if pair_block else
                                out["flip_accept"]),
        "responsibility_switch_rate": (
            out["event_flip_switch_rate"] if event_block else
            out["pair_flip_switch_rate"] if pair_block else
            out["flip_switch_rate"]),
    }
    report["passed"] = bool(
        report["rhat_max"] < 1.01
        and report["ess_min"] > 400
        and report["divergences"] == 0
        and report["posterior_mean_max_error"] < 0.02
        and report["z_probability_max_error"] < 0.02)
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def conditional_mixture_control(device: str) -> dict:
    """Exact control for one-coordinate Gaussian-conditional i-SIR."""
    return _gaussian_conditional_mixture_control(device, event_block=False)


def event_block_mixture_control(device: str) -> dict:
    """Exact control for coherent event-block Gaussian-conditional i-SIR."""
    return _gaussian_conditional_mixture_control(device, event_block=True)


def pair_block_mixture_control(device: str,
                               weighting: str = "uniform") -> dict:
    """Exact control for four-assignment total/polygon conditional i-SIR."""
    return _gaussian_conditional_mixture_control(
        device, pair_block=True, pair_weighting=weighting)


def sparse_event_assignment_control(device: str, full: bool = False,
                                    weighting: str = "responsibility") -> dict:
    """Four-dimensional control for sparse or complete assignment mixtures.

    The sparse variant enumerates at most two slabs plus all-slab and therefore
    omits the four three-slab proposal components.  The complete variant
    exercises the production fallback which enumerates all 2^k assignments.
    In both cases the prior factorises into correlated pairs, giving an
    independent dense-quadrature reference without trusting the sampler under
    test.
    """
    label = ("full" if full else "sparse") + f"/{weighting}"
    print(f"\n=== exact {label} event-assignment control ===", flush=True)
    dim, correlation, rho0, spike_sd = 4, 0.8, 0.1, 0.05
    y = torch.tensor([0.55, -0.25, 0.35, 0.05])
    flow = LinearGaussianFlow(dim, correlation)
    den = SpikeSlabDenoiser(flow, y, rho0=rho0, spike_sd=spike_sd,
                            slab_scale=1.0)

    grid = torch.linspace(-6, 6, 801, dtype=torch.float64)
    g0, g1 = torch.meshgrid(grid, grid, indexing="ij")
    pair_points = torch.stack([g0.flatten(), g1.flatten()], 1)
    reference_mean, reference_z = [], []
    for start in (0, 2):
        pair_flow = LinearGaussianFlow(2, correlation)
        pair_den = SpikeSlabDenoiser(
            pair_flow, y[start:start + 2], rho0=rho0,
            spike_sd=spike_sd, slab_scale=1.0)
        with torch.no_grad():
            logp = (pair_flow.log_prob_s(pair_points.float()).double()
                    + pair_den.log_lik_marginal(
                        pair_points.float(), spike_sd).double())
            weight = torch.softmax(logp, 0)
            reference_mean.append((weight[:, None] * pair_points).sum(0))
            reference_z.append((
                weight[:, None]
                * pair_den.z_prob_given_s(
                    pair_points.float(), spike_sd).double()).sum(0))
    reference_mean = torch.cat(reference_mean)
    reference_z = torch.cat(reference_z)

    covariance = flow.L @ flow.L.T
    precision = torch.linalg.inv(covariance)
    started = time.time()
    max_slab = dim if full else 2
    out = den.run_hmc(
        n_draws=1000, warmup=600, chains=16, n_leapfrog=16,
        n_flip=0, event_flip_sweeps=1, event_flip_candidates=12,
        event_flip_blocks=[torch.arange(dim)],
        event_assignment_max_slab=max_slab, flip_precision=precision,
        event_assignment_weighting=weighting,
        flip_block=1,
        mass_matrix="shared_diagonal", seed=97, device=device,
        verbose=False)
    report = {
        "correlation": correlation,
        "dim": dim,
        "enumerated_max_slab": max_slab,
        "proposal_components": 2 ** dim if full else 12,
        "assignment_weighting": weighting,
        "seconds": time.time() - started,
        "rhat_max": float(split_rhat(out["s_chains"]).max()),
        "ess_min": float(ess(out["s_chains"]).min()),
        "divergences": int(out["divergences"].sum()),
        "posterior_mean_max_error": float(
            (out["s"].mean(0) - reference_mean).abs().max()),
        "z_probability_max_error": float(
            (out["z_prob"] - reference_z).abs().max()),
        "selection_rate": out["event_flip_accept"],
        "responsibility_switch_rate": out["event_flip_switch_rate"],
    }
    report["passed"] = bool(
        report["rhat_max"] < 1.01
        and report["ess_min"] > 400
        and report["divergences"] == 0
        and report["posterior_mean_max_error"] < 0.02
        and report["z_probability_max_error"] < 0.02)
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def direct_inputs(max_sims: int):
    setup = Setup(variant="base", load_bank=False)
    bank = simbank.load(max_sims)
    train_ev = setup.train_ev_mask
    poly_is_train = setup.poly_is_train
    keep_poly = ~setup.sim.poly_empty_mask("Train")
    poly_event = setup.sim.poly_event_index("Train")[keep_poly]

    total_raw = bank["total"][:, train_ev].contiguous()
    poly_raw_all = bank["poly"][:, poly_is_train].contiguous()
    poly_raw = poly_raw_all[:, keep_poly]
    total = dequantise_counts(total_raw, 1101)
    poly = dequantise_counts(poly_raw_all, 1102)[:, keep_poly]
    x = torch.cat([total, poly], 1)
    x_mean = x.mean(0)
    x_sd = x.std(0).clamp_min(1e-6)

    n_event = total.shape[1]
    corr = torch.zeros(poly.shape[1])
    for start in range(0, len(x), 4096):
        xb = (x[start:start + 4096] - x_mean) / x_sd
        corr += (xb[:, n_event:]
                 * xb[:, :n_event][:, poly_event]).sum(0)
    corr /= max(len(x) - 1, 1)

    partner = torch.empty(x.shape[1], dtype=torch.long)
    partner_corr = torch.empty(x.shape[1])
    polygon_dim = n_event + torch.arange(poly.shape[1])
    partner[polygon_dim] = poly_event
    partner_corr[polygon_dim] = corr
    for event in range(n_event):
        at = torch.where(poly_event == event)[0]
        best = at[corr[at].abs().argmax()]
        partner[event] = n_event + best
        partner_corr[event] = corr[best]

    y_total = dequantise_counts(setup.log_total[setup.train_ev].contiguous(),
                                2101)
    y_poly = dequantise_counts(setup.log_poly[setup.train_poly].contiguous(),
                               2102)[keep_poly]
    y_std = (torch.cat([y_total, y_poly]) - x_mean) / x_sd

    exact = (total_raw[:, poly_event] == poly_raw).all(0)
    return (setup, bank, x, x_mean, x_sd, y_std, poly_event, corr,
            partner, partner_corr, exact)


def load_direct_flow(dim: int):
    path = CACHE_DIR / "marginal_flow_rnpe_direct.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if int(checkpoint["meta"]["dim"]) != dim:
        raise RuntimeError("direct marginal-flow dimension mismatch")
    flow = MarginalFlow(dim)
    flow.load_state_dict(checkpoint["state"])
    return flow.eval(), checkpoint["meta"]


def geometry_diagnostics(max_sims: int, device: str):
    print("\n=== trained direct-flow geometry ===", flush=True)
    (setup, bank, x, x_mean, x_sd, y_std, poly_event, corr,
     partner, partner_corr, exact) = direct_inputs(max_sims)
    dim = x.shape[1]
    flow, meta = load_direct_flow(dim)
    dev = torch.device(device)
    flow.to(dev)

    report = {
        "n_sims": len(x),
        "dim": dim,
        "exact_total_polygon_columns": int(exact.sum()),
        "corr_quantiles": quantiles(corr, (0, .01, .1, .5, .9, .99, 1)),
        "n_abs_corr_gt_0.95": int((corr.abs() > .95).sum()),
        "n_abs_corr_gt_0.99": int((corr.abs() > .99).sum()),
        "n_abs_corr_gt_0.999": int((corr.abs() > .999).sum()),
        "observed_abs_z_quantiles": quantiles(y_std.abs(),
                                               (0, .5, .9, .99, 1)),
        "flow_best_validation_nll": float(meta["best_val"]),
    }

    # Reproduce train_marginal_flow's exact seed-17 split and inspect genuine
    # held-out rows. Under a calibrated flow these map to iid N(0, I) base
    # coordinates, a much stronger diagnostic than mean validation NLL alone.
    split_gen = torch.Generator(device="cpu").manual_seed(17)
    validation_idx = torch.randperm(len(x), generator=split_gen)[:512]
    s_bank = ((x[validation_idx] - x_mean) / x_sd).to(dev)
    y = y_std[None, :].to(dev)
    with torch.no_grad():
        z = (s_bank - flow.z_mean) / flow.z_std
        outside_by_layer = []
        for layer in flow.layers:
            transformed = z[:, ~layer.mask]
            outside_by_layer.append({
                "max_abs": float(transformed.abs().max().cpu()),
                "n_abs_gt_5_8": int((transformed.abs() > 5.8).sum().cpu()),
                "n_abs_ge_6": int((transformed.abs() >= 6.0).sum().cpu()),
                "n_values": transformed.numel(),
            })
            z, _ = layer(z, torch.zeros(len(z), 0, device=dev))
        u_bank = z.cpu()
        report["bank_base_abs_quantiles"] = quantiles(
            u_bank.abs(), (.5, .9, .99, .999, 1))
        report["bank_base_coordinate_mean_abs_quantiles"] = quantiles(
            u_bank.mean(0).abs(), (.5, .9, .99, 1))
        report["bank_base_coordinate_sd_quantiles"] = quantiles(
            u_bank.std(0), (0, .01, .1, .5, .9, .99, 1))
        uu = ((u_bank[:, :128] - u_bank[:, :128].mean(0))
              / u_bank[:, :128].std(0).clamp_min(1e-8))
        base_corr = uu.T @ uu / (len(uu) - 1)
        offdiag = base_corr[~torch.eye(128, dtype=torch.bool)]
        report["bank_base_corr_abs_quantiles_first_128"] = quantiles(
            offdiag.abs(), (.5, .9, .99, 1))
        report["spline_inputs_by_layer"] = outside_by_layer

        u_y = flow.to_base_s(y)
        roundtrip = flow.push(u_y)
        report["observed_base_abs_quantiles"] = quantiles(
            u_y.abs().cpu(), (0, .5, .9, .99, 1))
        report["observed_roundtrip_max_error"] = float(
            (roundtrip - y).abs().max().cpu())

        # Stable neural-spline implementations impose positive minimum bin
        # widths/heights.  The project implementation currently uses a raw
        # softmax, so inspect whether training has collapsed bins and created
        # extreme local slopes/curvature at the actual observation.
        z_obs = (y - flow.z_mean) / flow.z_std
        observed_spline_bins = []
        for layer in flow.layers:
            widths_u, heights_u, derivs_u = layer._params(
                z_obs[:, layer.mask], torch.zeros(1, 0, device=dev))
            widths = F.softmax(widths_u, -1) * 2 * layer.tail_bound
            heights = F.softmax(heights_u, -1) * 2 * layer.tail_bound
            derivatives = F.softplus(derivs_u + 0.5413) + 1e-3
            slopes = heights / widths.clamp_min(torch.finfo(widths.dtype).tiny)
            observed_spline_bins.append({
                "width_quantiles": quantiles(
                    widths.cpu(), (0, .001, .01, .5, .99, .999, 1)),
                "height_quantiles": quantiles(
                    heights.cpu(), (0, .001, .01, .5, .99, .999, 1)),
                "slope_quantiles": quantiles(
                    slopes.cpu(), (0, .001, .01, .5, .99, .999, 1)),
                "derivative_quantiles": quantiles(
                    derivatives.cpu(), (0, .001, .01, .5, .99, .999, 1)),
                "n_width_lt_1e_4": int((widths < 1e-4).sum().cpu()),
                "n_height_lt_1e_4": int((heights < 1e-4).sum().cpu()),
            })
            z_obs, _ = layer(z_obs, torch.zeros(1, 0, device=dev))
        report["observed_spline_bins_by_layer"] = observed_spline_bins

    # Selected Jacobian rows are enough to distinguish a separable/diagonal
    # map from the dense production map without materialising a 612x612 graph.
    counts = torch.bincount(poly_event, minlength=113)
    single_events = torch.where(counts == 1)[0][:12]
    selected = [0, 1, 2, 10, 25, 50, 75, 100, 113, 200, 300, 400, 500, 611]
    paired = []
    for event in single_events.tolist():
        polygon = int(torch.where(poly_event == event)[0][0])
        paired.append((event, 113 + polygon))
        selected.extend([event, 113 + polygon])
    selected = list(dict.fromkeys(selected))

    u = flow.to_base_s(y).detach().requires_grad_(True)
    pushed = flow.push_grad(u)
    jac_rows = []
    for j, coordinate in enumerate(selected):
        grad = torch.autograd.grad(
            pushed[0, coordinate], u, retain_graph=j < len(selected) - 1)[0]
        jac_rows.append(grad[0].detach().cpu())
    J = torch.stack(jac_rows)
    energy = J.square()
    participation = (energy.sum(1).square()
                     / energy.square().sum(1).clamp_min(1e-30))
    same_index = torch.tensor(selected)
    offdiag_energy = (1.0 - energy[torch.arange(len(selected)), same_index]
                      / energy.sum(1).clamp_min(1e-30))
    Jn = J / J.norm(dim=1, keepdim=True).clamp_min(1e-12)
    row_cos = Jn @ Jn.T
    row_cos.fill_diagonal_(0)
    singular = torch.linalg.svdvals(J)
    report["selected_jacobian"] = {
        "n_rows": len(selected),
        "row_norm_quantiles": quantiles(J.norm(dim=1)),
        "effective_input_count_quantiles": quantiles(participation),
        "off_same_index_energy_quantiles": quantiles(offdiag_energy),
        "row_abs_cosine_quantiles": quantiles(row_cos.abs(),
                                               (.5, .9, .99, 1)),
        "singular_max": float(singular.max()),
        "singular_min": float(singular.min()),
        "condition": float(singular.max() / singular.min()),
        "single_polygon_pair_cosines": [
            {"event_dim": event, "polygon_dim": polygon,
             "cosine": float((Jn[selected.index(event)]
                              * Jn[selected.index(polygon)]).sum())}
            for event, polygon in paired
        ],
    }
    flow.cpu()
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report, (y_std, partner, partner_corr)


def production_probe(max_sims: int, device: str, n_flip: int, chains: int,
                     warmup: int, draws: int):
    print(f"\n=== production probe: n_flip={n_flip} ===", flush=True)
    (_, _, x, _, _, y_std, _, _, partner, partner_corr,
     _) = direct_inputs(max_sims)
    flow, _ = load_direct_flow(x.shape[1])
    den = SpikeSlabDenoiser(flow, y_std, rho0=0.1, spike_sd=0.05,
                            slab_scale=1.0)

    original_flip = den._mode_flip
    flip_calls = 0
    accepted_warmup = torch.zeros(())
    accepted_sample = torch.zeros(())
    net_switch_warmup = torch.zeros(())
    net_switch_sample = torch.zeros(())
    chains_changed_warmup = torch.zeros(())
    chains_changed_sample = torch.zeros(())

    def measured_flip(s, log_pri, log_lik, spike_sd, gen, cpu_gen, dev,
                      n_flip_arg, flip_block, flip_partner=None,
                      flip_corr=None, flip_candidates=1,
                      flip_precision=None):
        nonlocal flip_calls, accepted_warmup, accepted_sample
        nonlocal net_switch_warmup, net_switch_sample
        nonlocal chains_changed_warmup, chains_changed_sample
        before = den.z_prob_given_s(s, spike_sd) > 0.5
        result = original_flip(
            s, log_pri, log_lik, spike_sd, gen, cpu_gen, dev, n_flip_arg,
            flip_block, flip_partner, flip_corr, flip_candidates,
            flip_precision)
        after = den.z_prob_given_s(result[0], spike_sd) > 0.5
        changed = before != after
        if flip_calls < warmup:
            accepted_warmup = accepted_warmup + result[3].detach().cpu()
            net_switch_warmup = net_switch_warmup + changed.sum().detach().cpu()
            chains_changed_warmup = (chains_changed_warmup
                                     + changed.any(1).sum().detach().cpu())
        else:
            accepted_sample = accepted_sample + result[3].detach().cpu()
            net_switch_sample = net_switch_sample + changed.sum().detach().cpu()
            chains_changed_sample = (chains_changed_sample
                                     + changed.any(1).sum().detach().cpu())
        flip_calls += 1
        return result

    den._mode_flip = measured_flip
    started = time.time()
    out = den.run_hmc(
        n_draws=draws, warmup=warmup, chains=chains, n_leapfrog=24,
        n_flip=n_flip, seed=2201, flip_partner=partner,
        flip_corr=partner_corr, device=device, verbose=True)

    divergences = out["divergences"].float()
    per_chain_logp = out["log_prob"].mean(1)
    inv_mass = out["inv_mass"]
    report = {
        "n_flip": n_flip,
        "chains": chains,
        "warmup": warmup,
        "draws": draws,
        "seconds": time.time() - started,
        "rhat_clean_max": float(split_rhat(out["s_chains"]).max()),
        "rhat_logp": float(split_rhat(out["log_prob"])),
        "ess_clean_min": float(ess(out["s_chains"]).min()),
        "ess_logp": float(ess(out["log_prob"])),
        "divergences_total": int(divergences.sum()),
        "divergent_chains": int((divergences > 0).sum()),
        "divergences_per_chain": [int(v) for v in divergences],
        "step_per_chain": [float(v) for v in out["step"]],
        "accept_per_chain": [float(v) for v in out["accept"]],
        "mean_logp_per_chain": [float(v) for v in per_chain_logp],
        "inv_mass_global_quantiles": quantiles(
            inv_mass, (0, .001, .01, .5, .99, .999, 1)),
        "inv_mass_min_per_chain": [float(v) for v in inv_mass.min(1).values],
        "inv_mass_max_per_chain": [float(v) for v in inv_mass.max(1).values],
        "accepted_warmup": int(accepted_warmup),
        "accepted_sample": int(accepted_sample),
        "net_responsibility_switches_warmup": int(net_switch_warmup),
        "net_responsibility_switches_sample": int(net_switch_sample),
        "chain_iterations_with_net_switch_warmup": int(chains_changed_warmup),
        "chain_iterations_with_net_switch_sample": int(chains_changed_sample),
    }
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-sims", type=int, default=245760)
    parser.add_argument("--skip-controls", action="store_true")
    parser.add_argument("--skip-geometry", action="store_true")
    parser.add_argument("--probe-flips", type=int, choices=(0, 24, 96))
    parser.add_argument("--probe-chains", type=int, default=16)
    parser.add_argument("--probe-warmup", type=int, default=800)
    parser.add_argument("--probe-draws", type=int, default=100)
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "phase6_rnpe_mechanism.json")
    args = parser.parse_args()

    result = {"device": args.device}
    if not args.skip_controls:
        result["analytic"] = analytic_controls(args.device)
    if not args.skip_geometry:
        geometry, _ = geometry_diagnostics(args.max_sims, args.device)
        result["geometry"] = geometry
    if args.probe_flips is not None:
        result["production_probe"] = production_probe(
            args.max_sims, args.device, args.probe_flips,
            args.probe_chains, args.probe_warmup, args.probe_draws)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(f"\nwrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
