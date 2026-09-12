"""Direct-count RNPE for diagnosing ODDRIN model misspecification.

This is a clean replacement for the invalid ``phase6_rnpe6`` run.  The old
run fitted a density to seven derived channels per event.  Besides an unsound
dependency filter, those channels can form a vector with more coordinates than
the independently dequantised counts from which it is derived (most visibly
for two-polygon events).  Its prior-predictive density can therefore still be
supported on a lower-dimensional manifold.

Here x is the direct, interpretable observation vector:

    [non-duplicated train-event totals, every non-empty train-polygon count]

When an event has one non-empty polygon, its total and polygon count are the
same observation, not two independent pieces of evidence.  Version 2 retains
the polygon (the scientifically more local flag) and drops that event-total
coordinate from the RNPE density.  The full event input is reconstructed only
when the cleaned vector is passed to the parameter NPE.

Each integer count is independently dequantised before either neural density is
trained.  This gives a proper full-dimensional density, maps every posterior
slab probability back to one real observation, and lets the RNPE parameter flow
condition on the same polygon-level data that exhibit the predictive bias.

The sampler itself is the z-marginalised base-space HMC plus mode-jump kernel in
``oddrin_npe.strategies.rnpe``.  Results fail closed: scientific flag/posterior artefacts
are not written unless R-hat, ESS, and divergence gates pass.

GPU host (from the project root):

    ODDRIN_SIM_DEVICE=cuda ODDRIN_TRAIN_DEVICE=cuda \
      python -W ignore models/rnpe_direct.py --max-sims 245760 \
      --stability
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path



import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from oddrin_npe.workflows.context import Setup, finalize
from oddrin_npe.simulation import bank as simbank
from oddrin_npe.core.config import CACHE_DIR, LOG_OFFSET, OUTPUT_DIR, resolve_train_device
from oddrin_npe.strategies.npe import NPEModel, load_model, save_model, train_npe
from oddrin_npe.strategies.rnpe import (MarginalFlow, SpikeSlabDenoiser, atom_mass, ess,
                             split_rhat, train_marginal_flow)
from oddrin_npe.core.summaries import (POLY_FEATURE_NAMES, all_polygon_features)


PIPELINE_TAG = "direct_counts_v2_dedup"

# Deliberately conservative spline geometry.  The v1 flow allowed bins to
# collapse and knot derivatives to exceed 100, then failed held-out base-space
# calibration.  These values keep the float32 inverse numerically reversible
# while retaining nonlinear marginal transforms across eight coupling layers.
FLOW_CONFIG = {
    "tail_bound": 8.0,
    "min_bin_width": 0.04,
    "min_bin_height": 0.04,
    "linear_tail_derivatives": True,
    "spline_parameter_bound": 1.0,
    "empirical_marginals": True,
    "marginal_knots": 257,
    "base_whitening": True,
}


def counts_from_log(x: torch.Tensor) -> torch.Tensor:
    """Recover the integer counts represented by log(count + LOG_OFFSET)."""
    return (x.exp() - LOG_OFFSET).clamp_min(0.0).round()


def dequantise_counts(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Independently dequantise integer counts with a reproducible CPU RNG."""
    count = counts_from_log(x)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.rand(count.shape, generator=gen, dtype=count.dtype)
    return torch.log(count + u + LOG_OFFSET)


def cache_signature(events, keep_poly: torch.Tensor,
                    keep_total: torch.Tensor) -> str:
    """Fingerprint the exact coordinate order represented by a checkpoint."""
    payload = {
        "pipeline": PIPELINE_TAG,
        "events": [
            {"name": e.name, "n_poly": e.n_poly,
             "empty": e.poly_empty.tolist()}
            for e in events if e.flag == "Train"
        ],
        "keep_poly": keep_poly.tolist(),
        "keep_total": keep_total.tolist(),
        "flow_config": FLOW_CONFIG,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def checked_cache(path: Path, expected: dict, what: str):
    """Load only a checkpoint built for this exact direct-count target."""
    if not path.exists():
        return None
    ckpt = torch.load(path, weights_only=True)
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    bad = {k: (meta.get(k), v) for k, v in expected.items()
           if meta.get(k) != v}
    if bad:
        detail = ", ".join(f"{k}: cached={a!r}, required={b!r}"
                           for k, (a, b) in bad.items())
        raise SystemExit(
            f"refusing incompatible {what} cache {path.name}: {detail}.\n"
            "Use a fresh --cache-name; the historical RNPE checkpoints must "
            "not be reused for the direct-count target.")
    return ckpt


def sampler_diagnostics(out: dict, ess_gate: float = 400.0,
                        coordinate_labels: list[str] | None = None) -> dict:
    """Convergence diagnostics on both latent counts and RNPE responsibilities."""
    s_ch = out["s_chains"]
    n_dim = s_ch.shape[-1]
    if coordinate_labels is None:
        coordinate_labels = [f"coordinate[{i}]" for i in range(n_dim)]
    if len(coordinate_labels) != n_dim:
        raise ValueError("coordinate_labels has the wrong length: "
                         f"{len(coordinate_labels)} != {n_dim}")
    rh_s, es_s = split_rhat(s_ch), ess(s_ch)
    rh_lp = split_rhat(out["log_prob"])
    es_lp = ess(out["log_prob"])

    z = out["z_resp_chains"]
    z_mean = z.mean((0, 1))
    # At probabilities numerically equal to 0 or 1 the responsibility is a
    # constant and R-hat is undefined.  Those dimensions do not carry Monte
    # Carlo ambiguity; gate the non-degenerate responsibilities directly.
    z_var = z.var((0, 1), unbiased=False)
    z_active = ((z_mean > 0.01) & (z_mean < 0.99) & (z_var > 1e-10))
    if z_active.any():
        rh_z_all, es_z_all = split_rhat(z), ess(z)
        rh_z = rh_z_all[z_active]
        es_z = es_z_all[z_active]
        rhat_z_max = float(torch.nan_to_num(rh_z, nan=torch.inf).max())
        ess_z_min = float(torch.nan_to_num(es_z, nan=0.0).min())
    else:
        rhat_z_max, ess_z_min = 1.0, float(s_ch.shape[0] * s_ch.shape[1])

    switch = out.get("flip_switch_per_coordinate")
    attempts = out.get("flip_attempt_per_coordinate")
    selected = out.get("flip_select_per_coordinate")
    hmc_switch = out.get("hmc_switch_per_coordinate")
    hmc_attempts = out.get("hmc_attempt_per_coordinate")
    event_switch = out.get("event_flip_switch_per_coordinate")
    event_attempts = out.get("event_flip_attempt_per_coordinate")
    event_selected = out.get("event_flip_select_per_coordinate")
    pair_switch = out.get("pair_flip_switch_per_coordinate")
    pair_attempts = out.get("pair_flip_attempt_per_coordinate")
    pair_selected = out.get("pair_flip_select_per_coordinate")
    h = s_ch.shape[1] // 2

    def records(indices: torch.Tensor) -> list[dict]:
        result = []
        for i_tensor in indices:
            i = int(i_tensor)
            chain_mean = s_ch[:, :, i].mean(1)
            chain_z_mean = z[:, :, i].mean(1)
            within_sd = s_ch[:, :, i].std(1)
            first = s_ch[:, :h, i].mean(1)
            second = s_ch[:, h:2 * h, i].mean(1)
            record = {
                "index": i, "label": coordinate_labels[i],
                "rhat_clean": float(rh_s[i]), "ess_clean": float(es_s[i]),
                "slab_probability": float(z_mean[i]),
                "rhat_slab_probability": float(rh_z_all[i]),
                "ess_slab_probability": float(es_z_all[i]),
                "clean_chain_mean_quantiles": quantiles(
                    chain_mean, (0.0, .1, .5, .9, 1.0)),
                "slab_chain_mean_quantiles": quantiles(
                    chain_z_mean, (0.0, .1, .5, .9, 1.0)),
                "within_chain_sd_quantiles": quantiles(
                    within_sd, (0.0, .1, .5, .9, 1.0)),
                "first_half_grand_mean": float(first.mean()),
                "second_half_grand_mean": float(second.mean()),
                "max_abs_chain_half_shift": float((second - first).abs().max()),
            }
            if switch is not None and attempts is not None:
                record["responsibility_switches"] = int(switch[i])
                record["mode_jump_coordinate_attempts"] = int(attempts[i])
                record["responsibility_switch_rate"] = (
                    float(switch[i] / attempts[i]) if attempts[i] > 0
                    else float("nan"))
                if selected is not None:
                    record["mode_jump_candidate_selections"] = int(selected[i])
                    record["mode_jump_candidate_selection_rate"] = (
                        float(selected[i] / attempts[i]) if attempts[i] > 0
                        else float("nan"))
            if hmc_switch is not None and hmc_attempts is not None:
                record["hmc_responsibility_switches"] = int(hmc_switch[i])
                record["hmc_coordinate_attempts"] = int(hmc_attempts[i])
                record["hmc_responsibility_switch_rate"] = (
                    float(hmc_switch[i] / hmc_attempts[i])
                    if hmc_attempts[i] > 0 else float("nan"))
            if event_switch is not None and event_attempts is not None:
                record["event_responsibility_switches"] = int(event_switch[i])
                record["event_coordinate_attempts"] = int(event_attempts[i])
                record["event_responsibility_switch_rate"] = (
                    float(event_switch[i] / event_attempts[i])
                    if event_attempts[i] > 0 else float("nan"))
                if event_selected is not None:
                    record["event_candidate_selections"] = int(event_selected[i])
                    record["event_candidate_selection_rate"] = (
                        float(event_selected[i] / event_attempts[i])
                        if event_attempts[i] > 0 else float("nan"))
            if pair_switch is not None and pair_attempts is not None:
                record["pair_responsibility_switches"] = int(pair_switch[i])
                record["pair_coordinate_attempts"] = int(pair_attempts[i])
                record["pair_responsibility_switch_rate"] = (
                    float(pair_switch[i] / pair_attempts[i])
                    if pair_attempts[i] > 0 else float("nan"))
                if pair_selected is not None:
                    record["pair_candidate_selections"] = int(pair_selected[i])
                    record["pair_candidate_selection_rate"] = (
                        float(pair_selected[i] / pair_attempts[i])
                        if pair_attempts[i] > 0 else float("nan"))
            result.append(record)
        return result

    n_show = min(10, n_dim)
    worst_clean_idx = torch.argsort(
        torch.nan_to_num(rh_s, nan=torch.inf), descending=True)[:n_show]
    if z_active.any():
        active_idx = torch.where(z_active)[0]
        order = torch.argsort(
            torch.nan_to_num(rh_z_all[active_idx], nan=torch.inf),
            descending=True)
        worst_slab_idx = active_idx[order[:min(n_show, len(active_idx))]]
    else:
        # Define these for `records`; the empty index produces an empty list.
        rh_z_all = torch.ones_like(rh_s)
        es_z_all = torch.full_like(es_s, float(s_ch.shape[0] * s_ch.shape[1]))
        worst_slab_idx = torch.empty(0, dtype=torch.long)

    def quantiles(v, p=(0.0, .01, .1, .5, .9, .99, 1.0)):
        v = torch.as_tensor(v, dtype=torch.float64).flatten()
        return [float(x) for x in torch.quantile(
            v, torch.tensor(p, dtype=torch.float64))]

    metric = out["inv_mass"]
    if out.get("mass_matrix") == "dense":
        metric_scales = torch.linalg.eigvalsh(metric)
    else:
        metric_scales = metric.flatten()

    diag = {
        "chains": int(s_ch.shape[0]),
        "draws": int(s_ch.shape[1]),
        "rhat_s_max": float(torch.nan_to_num(rh_s, nan=torch.inf).max()),
        "rhat_s_median": float(torch.nanmedian(rh_s)),
        "ess_s_min": float(torch.nan_to_num(es_s, nan=0.0).min()),
        "ess_s_median": float(torch.nanmedian(es_s)),
        "rhat_log_prob": float(rh_lp),
        "ess_log_prob": float(es_lp),
        "rhat_z_max": rhat_z_max,
        "ess_z_min": ess_z_min,
        "z_active_dims": int(z_active.sum()),
        "divergences": int(out["divergences"].sum()),
        "hmc_accept_mean": float(out["accept"].mean()),
        "flip_accept": float(out["flip_accept"]),
        "flip_switch_rate": float(out.get("flip_switch_rate", float("nan"))),
        "hmc_switch_rate": float(out.get("hmc_switch_rate", float("nan"))),
        "event_flip_accept": float(out.get("event_flip_accept", float("nan"))),
        "event_flip_switch_rate": float(
            out.get("event_flip_switch_rate", float("nan"))),
        "pair_flip_accept": float(out.get("pair_flip_accept", float("nan"))),
        "pair_flip_switch_rate": float(
            out.get("pair_flip_switch_rate", float("nan"))),
        "step_mean": float(out["step"].mean()),
        "leapfrog_mean": float(out.get("leapfrog_mean", float("nan"))),
        "trajectory_length_mean": float(
            out["step"].mean() * out.get("leapfrog_mean", float("nan"))),
        "step_per_chain": [float(x) for x in out["step"]],
        "hmc_accept_per_chain": [float(x) for x in out["accept"]],
        "divergences_per_chain": [int(x) for x in out["divergences"]],
        "mean_log_prob_per_chain": [float(x) for x in out["log_prob"].mean(1)],
        "mass_matrix": out.get("mass_matrix", "unknown"),
        "inv_mass_scale_quantiles": quantiles(metric_scales),
        "worst_clean_coordinates": records(worst_clean_idx),
        "worst_slab_coordinates": records(worst_slab_idx),
        # The ranked records above keep console output concise; retaining every
        # coordinate makes a failed production run fully diagnosable without
        # repeating hours of CUDA sampling merely because a scientifically
        # important event fell outside the top ten of one scalar diagnostic.
        "all_coordinate_diagnostics": records(torch.arange(n_dim)),
    }
    if switch is not None and attempts is not None:
        rates = switch / attempts.clamp_min(1)
        diag["responsibility_switch_count"] = int(switch.sum())
        diag["mode_jump_coordinate_attempt_count"] = int(attempts.sum())
        diag["flip_switch_rate_per_coordinate_quantiles"] = quantiles(rates)
        diag["flip_attempts_per_coordinate_quantiles"] = quantiles(attempts)
        if selected is not None:
            diag["flip_selection_rate_per_coordinate_quantiles"] = quantiles(
                selected / attempts.clamp_min(1))
    if hmc_switch is not None and hmc_attempts is not None:
        hmc_rates = hmc_switch / hmc_attempts.clamp_min(1)
        diag["hmc_responsibility_switch_count"] = int(hmc_switch.sum())
        diag["hmc_coordinate_attempt_count"] = int(hmc_attempts.sum())
        diag["hmc_switch_rate_per_coordinate_quantiles"] = quantiles(hmc_rates)
    if event_switch is not None and event_attempts is not None:
        event_rates = event_switch / event_attempts.clamp_min(1)
        diag["event_responsibility_switch_count"] = int(event_switch.sum())
        diag["event_coordinate_attempt_count"] = int(event_attempts.sum())
        diag["event_switch_rate_per_coordinate_quantiles"] = quantiles(
            event_rates)
        diag["event_attempts_per_coordinate_quantiles"] = quantiles(
            event_attempts)
        if event_selected is not None:
            diag["event_selection_rate_per_coordinate_quantiles"] = quantiles(
                event_selected / event_attempts.clamp_min(1))
    if pair_switch is not None and pair_attempts is not None:
        pair_rates = pair_switch / pair_attempts.clamp_min(1)
        diag["pair_responsibility_switch_count"] = int(pair_switch.sum())
        diag["pair_coordinate_attempt_count"] = int(pair_attempts.sum())
        diag["pair_switch_rate_per_coordinate_quantiles"] = quantiles(pair_rates)
        diag["pair_attempts_per_coordinate_quantiles"] = quantiles(pair_attempts)
        if pair_selected is not None:
            diag["pair_selection_rate_per_coordinate_quantiles"] = quantiles(
                pair_selected / pair_attempts.clamp_min(1))
    diag["rhat_clean_quantiles"] = quantiles(rh_s)
    diag["ess_clean_quantiles"] = quantiles(es_s)
    if z_active.any():
        diag["rhat_slab_active_quantiles"] = quantiles(rh_z)
        diag["ess_slab_active_quantiles"] = quantiles(es_z)
    diag["log_prob_first_half_mean_per_chain"] = [
        float(x) for x in out["log_prob"][:, :h].mean(1)]
    diag["log_prob_second_half_mean_per_chain"] = [
        float(x) for x in out["log_prob"][:, h:2 * h].mean(1)]
    diag["converged"] = bool(
        diag["rhat_s_max"] < 1.01
        and diag["ess_s_min"] > ess_gate
        and diag["rhat_log_prob"] < 1.01
        and diag["ess_log_prob"] > ess_gate
        and diag["rhat_z_max"] < 1.01
        and diag["ess_z_min"] > ess_gate
        and diag["divergences"] == 0
    )
    return diag


def print_diagnostics(label: str, d: dict, n_dim: int):
    verdict = "CONVERGED" if d["converged"] else "NOT CONVERGED"
    print(f"\n{label} convergence ({d['chains']} chains x {d['draws']} draws):")
    print(f"  clean x: R-hat max {d['rhat_s_max']:.4f}, "
          f"ESS min/median {d['ess_s_min']:.0f}/{d['ess_s_median']:.0f}")
    print(f"  slab P : R-hat max {d['rhat_z_max']:.4f}, "
          f"ESS min {d['ess_z_min']:.0f} over {d['z_active_dims']}/{n_dim} "
          "non-constant dims")
    print(f"  log p  : R-hat {d['rhat_log_prob']:.4f}, "
          f"ESS {d['ess_log_prob']:.0f}")
    print(f"  HMC/mode-jump accept {d['hmc_accept_mean']:.3f}/"
          f"{d['flip_accept']:.3f}; responsibility-switch rate "
          f"HMC {d['hmc_switch_rate']:.3f}, jump "
          f"{d['flip_switch_rate']:.3f}; divergences {d['divergences']}")
    if math.isfinite(d["event_flip_accept"]):
        print(f"  event-jump select {d['event_flip_accept']:.3f}; "
              f"responsibility-switch rate "
              f"{d['event_flip_switch_rate']:.3f}")
    if math.isfinite(d["pair_flip_accept"]):
        print(f"  total/polygon-pair select {d['pair_flip_accept']:.3f}; "
              f"responsibility-switch rate {d['pair_flip_switch_rate']:.3f}")
    print(f"  per-chain step range [{min(d['step_per_chain']):.3g}, "
          f"{max(d['step_per_chain']):.3g}], HMC accept range "
          f"[{min(d['hmc_accept_per_chain']):.3f}, "
          f"{max(d['hmc_accept_per_chain']):.3f}], metric "
          f"{d['mass_matrix']}")
    for kind, key in (("worst clean", "worst_clean_coordinates"),
                      ("worst slab P", "worst_slab_coordinates")):
        text = ", ".join(
            f"{r['label']} (R-hat {r['rhat_clean' if key == 'worst_clean_coordinates' else 'rhat_slab_probability']:.3f})"
            for r in d[key][:3])
        if text:
            print(f"  {kind}: {text}")
    print(f"  VERDICT: {verdict} (R-hat < 1.01, ESS > 400, 0 divergences)",
          flush=True)


def marginal_flow_calibration(flow: MarginalFlow, x_std: torch.Tensor,
                              seed: int = 17, max_rows: int = 4096,
                              device=None) -> dict:
    """Held-out checks which validation NLL alone cannot provide.

    If q(x) is calibrated, genuinely held-out bank rows map approximately to
    N(0, I).  We also require the sampling and density directions of the spline
    to round-trip in float32; HMC alternates those directions after every
    summary-space mode proposal, so numerical reversibility is load-bearing.
    """
    dev = torch.device(device) if device is not None else resolve_train_device()
    n = len(x_std)
    n_val = max(1, int(0.1 * n))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randperm(n, generator=gen)[:min(n_val, max_rows)]
    flow_dev = next(flow.parameters()).device
    flow.to(dev).eval()
    base_parts, reconstruction_max = [], 0.0
    with torch.no_grad():
        for k0 in range(0, len(idx), 512):
            s = x_std[idx[k0:k0 + 512]].to(dev)
            u = flow.to_base_s(s)
            reconstructed = flow.push(u)
            reconstruction_max = max(
                reconstruction_max, float((reconstructed - s).abs().max()))
            base_parts.append(u.cpu())
    u = torch.cat(base_parts)
    mean_abs = u.mean(0).abs()
    sd = u.std(0)
    z = (u - u.mean(0)) / sd.clamp_min(1e-8)
    corr = z.T @ z / max(len(z) - 1, 1)
    corr.fill_diagonal_(0)

    def qs(v, p=(0.0, .01, .5, .99, 1.0)):
        return [float(x) for x in torch.quantile(
            v.flatten().to(torch.float64), torch.tensor(p, dtype=torch.float64))]

    report = {
        "n_heldout": len(u),
        "finite": bool(torch.isfinite(u).all()),
        "roundtrip_max_abs_error": reconstruction_max,
        "base_abs_quantiles": qs(u.abs(), (0, .5, .9, .99, .999, 1)),
        "coordinate_mean_abs_quantiles": qs(mean_abs),
        "coordinate_sd_quantiles": qs(sd),
        "max_abs_offdiag_correlation": float(corr.abs().max()),
        "fraction_abs_gt_3": float((u.abs() > 3).float().mean()),
        "fraction_abs_gt_5": float((u.abs() > 5).float().mean()),
        "gates": {
            "roundtrip_max_abs_error_lt": 5e-3,
            "coordinate_mean_abs_max_lt": 0.30,
            "coordinate_sd_min_gt": 0.70,
            "coordinate_sd_max_lt": 1.40,
            "max_abs_offdiag_correlation_lt": 0.25,
            "base_abs_max_lt": 10.0,
            "fraction_abs_gt_3_lt": 0.01,
            "fraction_abs_gt_5_lt": 0.001,
        },
    }
    report["passed"] = bool(
        report["finite"]
        and report["roundtrip_max_abs_error"] < 5e-3
        and float(mean_abs.max()) < 0.30
        and float(sd.min()) > 0.70
        and float(sd.max()) < 1.40
        and report["max_abs_offdiag_correlation"] < 0.25
        and float(u.abs().max()) < 10.0
        and report["fraction_abs_gt_3"] < 0.01
        and report["fraction_abs_gt_5"] < 0.001
    )
    flow.to(flow_dev)
    return report


def gaussian_flip_precision(x_std: torch.Tensor, ridge: float = 0.02,
                            max_rows: int = 65536, seed: int = 711,
                            device=None) -> tuple[torch.Tensor, dict]:
    """Fit a regularised Gaussian proposal to the prior-predictive bank.

    This does not replace the learned marginal flow in the RNPE target.  Its
    precision matrix supplies only the cheap one-coordinate conditional
    proposal used by i-SIR; every candidate is still reweighted with the exact
    learned-flow density.  Conditioning on the untouched coordinates avoids
    proposing a polygon independently of the event total and its siblings.
    """
    if not 0 < ridge < 1:
        raise ValueError("Gaussian proposal ridge must lie in (0, 1)")
    n, dim = x_std.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(n, generator=gen)[:min(n, max_rows)]
    dev = torch.device(device) if device is not None else resolve_train_device()
    sample = x_std[idx].to(dev)
    sample = sample - sample.mean(0)
    covariance = sample.T @ sample / max(len(sample) - 1, 1)
    covariance = ((1 - ridge) * covariance
                  + ridge * torch.eye(dim, dtype=sample.dtype, device=dev))
    covariance = 0.5 * (covariance + covariance.T)
    chol = torch.linalg.cholesky(covariance)
    precision = torch.cholesky_inverse(chol)
    conditional_sd = torch.diagonal(precision).rsqrt()

    def qs(v):
        return [float(q) for q in torch.quantile(
            v.to(torch.float64),
            torch.tensor([0.0, .01, .1, .5, .9, .99, 1.0],
                         dtype=torch.float64, device=dev))]

    report = {
        "rows": int(len(sample)),
        "ridge": float(ridge),
        "conditional_sd_quantiles": qs(conditional_sd),
        "covariance_eigenvalue_quantiles": qs(torch.linalg.eigvalsh(covariance)),
    }
    return precision.cpu(), report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="rnpe_direct_v2")
    ap.add_argument("--cache-name", default=None)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--bank", type=Path, help="Gaussian simulation bank from models/build_bank.py")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--flow-epochs", type=int, default=150)
    ap.add_argument("--flow-patience", type=int, default=12)
    ap.add_argument("--deq-seed", type=int, default=1101,
                    help="bank dequantisation seed; totals and polygons use "
                         "independent streams")
    ap.add_argument("--obs-seed", type=int, default=2101)
    ap.add_argument("--rho0", type=float, default=0.1,
                    help="prior probability a coordinate is misspecified")
    ap.add_argument("--spike-sd", type=float, default=0.05)
    ap.add_argument("--slab-scale", type=float, default=1.0)
    ap.add_argument("--chains", type=int, default=128)
    ap.add_argument("--draws", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--leapfrog", type=int, default=24)
    ap.add_argument("--n-flip", type=int, default=24)
    ap.add_argument("--flip-candidates", type=int, default=8,
                    help="i-SIR candidates per mode-jump block (including "
                         "the current state); 1 selects historical MH")
    ap.add_argument("--unpaired-flips", action="store_true",
                    help="use one-coordinate i-SIR blocks instead of the "
                         "event-total/polygon proposal pairs")
    ap.add_argument("--conditional-flips", action="store_true",
                    help="use one-coordinate Gaussian full-conditional prior "
                         "proposals, exactly corrected by the learned flow")
    ap.add_argument("--flip-ridge", type=float, default=0.02,
                    help="ridge shrinkage for --conditional-flips proposal")
    ap.add_argument("--event-flips", type=int, default=0,
                    help="coherent event-block i-SIR sweeps per HMC iteration")
    ap.add_argument("--event-flip-candidates", type=int, default=8,
                    help="i-SIR candidates for each coherent event-block move")
    ap.add_argument("--event-assignment-max-slab", type=int, default=2,
                    help="enumerate event assignments with at most this many "
                         "slabs, plus the all-slab assignment")
    ap.add_argument("--event-all-assignments", action="store_true",
                    help="enumerate all 2^k spike/slab assignments in each "
                         "eligible event block; this closes the omitted "
                         "3..k-1 slab transition gap in modest blocks")
    ap.add_argument("--event-max-dim", type=int, default=12,
                    help="largest block used by assignment-enumerating event "
                         "proposals")
    ap.add_argument("--include-singleton-events", action="store_true",
                    help="also scan one-coordinate events systematically; "
                         "useful when random coordinate visits are too sparse")
    ap.add_argument("--event-assignment-explore", type=float, default=0.1,
                    help="mix this much exploration into the rest-conditioned "
                         "event-assignment proposal weights")
    ap.add_argument("--event-assignment-weighting",
                    choices=("responsibility", "gaussian_evidence"),
                    default="responsibility",
                    help="proposal-only assignment weighting; joint Gaussian "
                         "evidence accounts for correlated spike constraints")
    ap.add_argument("--pair-flips", type=int, default=0,
                    help="systematic total/polygon pair-block sweeps per iteration")
    ap.add_argument("--pair-flip-candidates", type=int, default=8,
                    help="i-SIR candidates for each total/polygon pair move")
    ap.add_argument("--pair-assignment-weighting",
                    choices=("uniform", "gaussian_evidence"),
                    default="uniform",
                    help="proposal-only assignment weights for pair moves")
    ap.add_argument("--pair-assignment-explore", type=float, default=0.1,
                    help="uniform exploration floor for evidence-weighted "
                         "pair assignments")
    ap.add_argument("--mass-matrix",
                    choices=("diagonal", "shared_diagonal", "dense"),
                    default="shared_diagonal")
    ap.add_argument("--hmc-device", default=None)
    ap.add_argument("--sim-device", default=None,
                    help="device for posterior-predictive simulation; defaults "
                         "to --hmc-device, then ODDRIN_SIM_DEVICE, then CPU")
    ap.add_argument("--stability", action="store_true",
                    help="repeat with an independent observation "
                         "dequantisation and require convergence again")
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true",
                    help="build and validate direct inputs, then exit before "
                         "training or cache loading")
    ap.add_argument("--flow-only", action="store_true",
                    help="train/load and calibrate q(x), then exit before the "
                         "parameter NPE and sampler")
    ap.add_argument("--flow-init-cache", default=None,
                    help="upgrade a compatible learned marginal-flow cache "
                         "with newly added exact post-processing layers")
    ap.add_argument("--denoise-only", action="store_true",
                    help="run q(x) calibration and denoising diagnostics but "
                         "skip parameter-NPE training and scientific outputs")
    args = ap.parse_args()

    if not 0 < args.rho0 < 1:
        ap.error("--rho0 must be in (0, 1)")
    if args.spike_sd <= 0 or args.slab_scale <= 0:
        ap.error("--spike-sd and --slab-scale must be positive")
    if args.chains < 2:
        ap.error("at least two chains are required for convergence gating")
    if not 0 < args.flip_ridge < 1:
        ap.error("--flip-ridge must lie in (0, 1)")
    if (args.event_flips < 0 or args.pair_flips < 0
            or args.event_flip_candidates < 2
            or args.pair_flip_candidates < 2):
        ap.error("block flips must be non-negative and candidates >= 2")
    if args.event_assignment_max_slab < 1 or args.event_max_dim < 1:
        ap.error("event assignment depth and maximum dimension must be positive")
    if args.event_all_assignments and args.event_max_dim > 16:
        ap.error("--event-all-assignments is capped at --event-max-dim 16 "
                 "to bound its exponential catalogue")
    if not 0 <= args.event_assignment_explore <= 1:
        ap.error("--event-assignment-explore must lie in [0, 1]")
    if not 0 <= args.pair_assignment_explore <= 1:
        ap.error("--pair-assignment-explore must lie in [0, 1]")
    if (args.event_flips or args.pair_flips) and not args.conditional_flips:
        ap.error("block flips currently require --conditional-flips so the "
                 "same validated full-conditional proposal supplies both kernels")

    # Setup constructs the simulator immediately, so its device must be
    # resolved before Setup rather than only when ``finalize`` is reached.
    # Falling back to the explicitly requested HMC device keeps direct CUDA
    # invocations on CUDA throughout even when the wrapper's environment was
    # not inherited by a detached tmux process.
    args.sim_device = (args.sim_device or args.hmc_device
                       or os.environ.get("ODDRIN_SIM_DEVICE"))
    if args.sim_device is not None:
        os.environ["ODDRIN_SIM_DEVICE"] = str(args.sim_device)

    cache_name = args.cache_name or args.name
    setup = Setup(variant="base", load_bank=False)
    print(f"simulator device: {setup.sim.device}")
    events, sim = setup.events, setup.sim
    train_ev = setup.train_ev_mask
    poly_is_train = setup.poly_is_train
    keep_poly = ~sim.poly_empty_mask("Train")
    n_event_full, n_poly = int(train_ev.sum()), int(keep_poly.sum())
    poly_event = sim.poly_event_index("Train")[keep_poly]
    train_events = [event for event in events if event.flag == "Train"]

    bank = simbank.load(args.max_sims, bank_dir=args.bank)
    n_bank = bank["theta"].shape[0]
    total_raw = bank["total"][:, train_ev].contiguous()
    poly_raw = bank["poly"][:, poly_is_train].contiguous()
    if poly_raw.shape[1] != keep_poly.numel():
        raise RuntimeError("train-polygon mask/order mismatch")

    # A one-polygon event's total is literally the same observed count as its
    # polygon.  Independent dequantisation makes the two columns continuous but
    # does not turn one datum into two independent observations; retaining both
    # made the v1 RNPE likelihood square the evidence and forced the flow to
    # learn a near-singular artificial jitter direction.  Detect the equality
    # on raw counts and keep only the more local polygon coordinate.
    poly_raw_kept = poly_raw[:, keep_poly]
    polygon_counts = torch.bincount(poly_event, minlength=n_event_full)
    single_events = torch.where(polygon_counts == 1)[0]
    single_polygons = torch.stack([
        torch.where(poly_event == e)[0][0] for e in single_events
    ]) if len(single_events) else torch.empty(0, dtype=torch.long)
    exact_single = ((total_raw[:, single_events]
                     == poly_raw_kept[:, single_polygons]).all(0)
                    if len(single_events) else torch.empty(0, dtype=torch.bool))
    keep_total = torch.ones(n_event_full, dtype=torch.bool)
    keep_total[single_events[exact_single]] = False
    kept_total_events = torch.where(keep_total)[0]
    dropped_total_events = torch.where(~keep_total)[0]
    dropped_total_polygons = torch.stack([
        torch.where(poly_event == e)[0][0] for e in dropped_total_events
    ]) if len(dropped_total_events) else torch.empty(0, dtype=torch.long)
    n_total = int(keep_total.sum())
    dim = n_total + n_poly

    coordinate_labels = [f"total:{train_events[int(e)].name}"
                         for e in kept_total_events]
    coordinate_labels.extend(
        f"polygon:{event.name}[{p}]"
        for event in train_events
        for p in range(event.n_poly)
        if not bool(event.poly_empty[p]))
    if len(coordinate_labels) != dim:
        raise RuntimeError("direct-count coordinate-label order mismatch")

    # Distinct streams are load-bearing. Reusing one seed in two separate calls
    # would restart the RNG and correlate the artificial total/polygon jitter.
    total_deq = dequantise_counts(total_raw, args.deq_seed)
    poly_deq = dequantise_counts(poly_raw, args.deq_seed + 1)
    x = torch.cat([total_deq[:, keep_total], poly_deq[:, keep_poly]], dim=1)
    x_mean, x_sd = x.mean(0), x.std(0).clamp_min(1e-6)

    # Correlation-aware mode-jump pairs. Every polygon is paired with its own
    # event total; a total is paired with its most-correlated polygon. This
    # preserves the strongest direct-count constraint in the proposal while
    # the exact learned flow density supplies the MH correction.
    total_basis_by_event = torch.full((n_event_full,), -1, dtype=torch.long)
    total_basis_by_event[kept_total_events] = torch.arange(n_total)
    paired_polygon = keep_total[poly_event]
    corr_poly = torch.zeros(n_poly)
    for k0 in range(0, n_bank, 4096):
        xb = (x[k0:k0 + 4096] - x_mean) / x_sd
        if paired_polygon.any():
            corr_poly[paired_polygon] += (
                xb[:, n_total:][:, paired_polygon]
                * xb[:, total_basis_by_event[poly_event[paired_polygon]]]
            ).sum(0)
    corr_poly /= max(n_bank - 1, 1)
    flip_partner = torch.full((dim,), -1, dtype=torch.long)
    flip_corr = torch.zeros(dim)
    poly_dim = n_total + torch.arange(n_poly)
    flip_partner[poly_dim[paired_polygon]] = total_basis_by_event[
        poly_event[paired_polygon]]
    flip_corr[poly_dim] = corr_poly
    for total_dim, e in enumerate(kept_total_events):
        at = torch.where(poly_event == e)[0]
        if not len(at):
            raise RuntimeError(f"train event {int(e)} has no non-empty polygon")
        best = at[corr_poly[at].abs().argmax()]
        flip_partner[total_dim] = n_total + best
        flip_corr[total_dim] = corr_poly[best]

    # Scientifically coherent mode-jump blocks: one retained event total (when
    # it is not a dropped duplicate) plus every non-empty polygon from that
    # event.  These blocks partition the RNPE coordinates exactly.
    event_flip_blocks = []
    for e in range(n_event_full):
        members = []
        if keep_total[e]:
            members.append(int(total_basis_by_event[e]))
        members.extend((n_total + torch.where(poly_event == e)[0]).tolist())
        if not members:
            raise RuntimeError(f"train event {e} has an empty RNPE block")
        event_flip_blocks.append(torch.tensor(members, dtype=torch.long))
    block_members = torch.cat(event_flip_blocks).sort().values
    if not torch.equal(block_members, torch.arange(dim)):
        raise RuntimeError("event mode-jump blocks do not partition coordinates")
    event_proposal_blocks = [
        block for block in event_flip_blocks
        if ((args.include_singleton_events or len(block) >= 2)
            and len(block) <= args.event_max_dim)
    ]
    if args.event_flips and not event_proposal_blocks:
        raise RuntimeError("no event block satisfies --event-max-dim")
    pair_flip_blocks = []
    for e in kept_total_events:
        total_dim = int(total_basis_by_event[e])
        for polygon in torch.where(poly_event == e)[0]:
            pair_flip_blocks.append(torch.tensor(
                [total_dim, n_total + int(polygon)], dtype=torch.long))
    if args.pair_flips and not pair_flip_blocks:
        raise RuntimeError("pair mode-jump kernel has no retained total/polygon pairs")

    probe = min(n_bank, 20000)
    am = atom_mass(x[:probe])
    print(f"bank: {n_bank} simulations")
    print(f"deduplication: dropped {int((~keep_total).sum())} event totals "
          f"which exactly duplicate their sole polygon; retained {n_total}")
    print(f"direct RNPE coordinates: {n_total} event totals + {n_poly} "
          f"non-empty polygons = {dim}")
    print(f"dequantisation atom check over {probe}: max {float(am.max()):.6f}, "
          f"median {float(am.median()):.6f}")
    print(f"event/polygon proposal correlations: median "
          f"{float(corr_poly[paired_polygon].median()):.3f}, range "
          f"[{float(corr_poly[paired_polygon].min()):.3f}, "
          f"{float(corr_poly[paired_polygon].max()):.3f}] over retained pairs")
    if args.event_flips:
        if args.event_all_assignments:
            n_assignment_components = sum(
                2 ** len(block) for block in event_proposal_blocks)
            catalogue = "all 2^k assignments"
        else:
            n_assignment_components = 0
            for block in event_proposal_blocks:
                k = len(block)
                n_assignment_components += sum(
                    math.comb(k, j)
                    for j in range(min(args.event_assignment_max_slab, k) + 1))
                if args.event_assignment_max_slab < k:
                    n_assignment_components += 1  # all-slab escape
            catalogue = (f"at most {args.event_assignment_max_slab} slabs plus "
                         "all-slab")
        print(f"assignment-enumerating event proposals: "
              f"{len(event_proposal_blocks)}/{len(event_flip_blocks)} blocks "
              f"with {1 if args.include_singleton_events else 2}.."
              f"{args.event_max_dim} coordinates"
              f"{' (single-coordinate events use the coordinate kernel)' if not args.include_singleton_events else ''}; "
              f"{catalogue} "
              f"({n_assignment_components} components total)")
    if float(am.max()) >= 0.01:
        raise SystemExit("dequantisation failed: the marginal-flow objective "
                         "would still contain an atom")
    if args.dry_run:
        print("DRY RUN PASSED: direct-count target is finite, continuous, and mapped")
        return 0

    signature = cache_signature(events, keep_poly, keep_total)
    expected = {"pipeline": PIPELINE_TAG, "signature": signature,
                "n_sims": n_bank, "dim": dim,
                "deq_seed": args.deq_seed,
                "n_retained_totals": n_total,
                "flow_config": FLOW_CONFIG}

    # 1. q(x): unconditional prior-predictive flow over direct counts.  This is
    # deliberately calibrated before the parameter NPE is trained: a failed
    # q(x) invalidates the denoising target, so spending another GPU training
    # run first would only obscure and delay that failure.
    flow_path = CACHE_DIR / f"marginal_flow_{cache_name}.pt"
    flow_ckpt = checked_cache(flow_path, expected, "marginal flow")
    flow = MarginalFlow(dim=dim, **FLOW_CONFIG)
    n_flow_params = sum(p.numel() for p in flow.parameters())
    print(f"marginal flow: D={dim}, {n_flow_params / 1e6:.2f}M parameters")
    if flow_ckpt is not None:
        flow.load_state_dict(flow_ckpt["state"])
        flow.eval()
        flow_val = float(flow_ckpt["meta"]["best_val"])
        flow_hist = flow_ckpt["meta"].get("history", [])
        print(f"loaded {flow_path.name} (validation -log p {flow_val:.3f})")
        flow_was_trained = False
    elif args.flow_init_cache is not None:
        init_path = CACHE_DIR / f"marginal_flow_{args.flow_init_cache}.pt"
        if not init_path.exists():
            raise SystemExit(f"flow initializer does not exist: {init_path}")
        init_ckpt = torch.load(init_path, weights_only=True)
        init_meta = init_ckpt.get("meta", {})
        if (init_meta.get("pipeline") != PIPELINE_TAG
                or init_meta.get("dim") != dim
                or init_meta.get("signature") == signature):
            # Equal signatures would imply it was already the requested
            # architecture and should have been loaded through `flow_path`.
            raise SystemExit("flow initializer is not a compatible pre-whitening "
                             "v2 direct-count checkpoint")
        missing, unexpected = flow.load_state_dict(init_ckpt["state"],
                                                   strict=False)
        allowed_missing = {"base_whitening_mean", "base_whitening_chol",
                           "base_whitening_fitted"}
        if set(missing) != allowed_missing or unexpected:
            raise SystemExit(f"unexpected initializer state mismatch: "
                             f"missing={missing}, unexpected={unexpected}")
        x_std = (x - x_mean) / x_sd
        split_gen = torch.Generator(device="cpu").manual_seed(17)
        permutation = torch.randperm(n_bank, generator=split_gen)
        train_idx = permutation[int(0.1 * n_bank):]
        dev = (torch.device(args.hmc_device) if args.hmc_device
               else resolve_train_device())
        flow.to(dev)
        flow.fit_base_whitening(x_std[train_idx].to(dev))
        flow.cpu().eval()
        flow_val = float(init_meta["best_val"])
        flow_hist = init_meta.get("history", [])
        flow_was_trained = True
        print(f"upgraded {init_path.name} with exact base whitening")
    else:
        flow_hist = []
        t0 = time.time()
        flow_val = train_marginal_flow(
            flow, (x - x_mean) / x_sd, epochs=args.flow_epochs,
            patience=args.flow_patience, seed=17, hist_out=flow_hist)
        print(f"marginal flow trained in {(time.time() - t0) / 60:.1f} min; "
              f"best validation -log p {flow_val:.3f} after "
              f"{len(flow_hist)} epochs")
        flow_was_trained = True

    flow_calibration = marginal_flow_calibration(
        flow, (x - x_mean) / x_sd, seed=17, device=args.hmc_device)
    flow_calibration_path = (OUTPUT_DIR
                             / f"rnpe_{args.name}_flow_calibration.json")
    flow_calibration_path.write_text(json.dumps(flow_calibration, indent=2))
    print("held-out marginal-flow calibration:")
    print(json.dumps(flow_calibration, indent=2), flush=True)
    if flow_was_trained:
        torch.save({"state": flow.state_dict(),
                    "meta": {**expected, "best_val": flow_val,
                             "history": flow_hist,
                             "calibration": flow_calibration}}, flow_path)
    if not flow_calibration["passed"]:
        raise SystemExit(
            "marginal flow failed held-out base-space calibration; no HMC or "
            f"scientific artefacts were run. See {flow_calibration_path.name}.")
    if args.flow_only:
        print("FLOW-ONLY GATE PASSED")
        return 0

    flip_precision = None
    if args.conditional_flips or args.event_flips or args.pair_flips:
        flip_precision, flip_precision_report = gaussian_flip_precision(
            (x - x_mean) / x_sd, ridge=args.flip_ridge,
            device=args.hmc_device)
        print("Gaussian conditional mode proposal:")
        print(json.dumps(flip_precision_report, indent=2), flush=True)

    # 2. q(theta | x): polygon-level NPE on the full direct inputs. Dropped
    # duplicate totals are reconstructed from their retained clean polygon
    # only when samples are passed into this conditional model.
    model = None
    if not args.denoise_only:
        npe_name = f"npe_{cache_name}"
        npe_path = CACHE_DIR / f"{npe_name}.pt"
        if checked_cache(npe_path, expected, "parameter NPE") is not None:
            model = load_model(events, npe_name)
            print(f"loaded {npe_path.name}")
        else:
            model = NPEModel(events, subset="Train", use_poly=True,
                             dim=setup.dim, transform=setup.transform)
            t0 = time.time()
            hist = train_npe(model, bank["theta"], poly_deq, total_deq,
                             max_epochs=args.epochs, patience=args.patience)
            print(f"parameter NPE trained in {(time.time() - t0) / 60:.1f} min; "
                  f"best validation loss {hist['best_val']:.4f}")
            save_model(model, npe_name, meta={**expected,
                                             "best_val": hist["best_val"]})

    # Observed direct counts in the exact training coordinate order.
    y_total_raw = setup.log_total[setup.train_ev].contiguous()
    y_poly_raw = setup.log_poly[setup.train_poly].contiguous()

    def observed_x(seed: int):
        yt = dequantise_counts(y_total_raw, seed)
        yp = dequantise_counts(y_poly_raw, seed + 1)
        yf = torch.cat([yt[keep_total], yp[keep_poly]])
        return yt, yp, yf, (yf - x_mean) / x_sd

    def denoise(seed: int, chains: int, label: str):
        _, _, _, y_std = observed_x(seed)
        den = SpikeSlabDenoiser(flow, y_std, rho0=args.rho0,
                                spike_sd=args.spike_sd,
                                slab_scale=args.slab_scale)
        t0 = time.time()
        out = den.run_hmc(n_draws=args.draws, warmup=args.warmup,
                          chains=chains, n_leapfrog=args.leapfrog,
                          n_flip=args.n_flip, seed=100 + seed,
                          flip_candidates=args.flip_candidates,
                          flip_block=1,
                          flip_partner=(None if (args.unpaired_flips
                                                or args.conditional_flips)
                                        else flip_partner),
                          flip_corr=(None if (args.unpaired_flips
                                             or args.conditional_flips)
                                     else flip_corr),
                          flip_precision=flip_precision,
                          event_flip_sweeps=args.event_flips,
                          event_flip_candidates=args.event_flip_candidates,
                          event_flip_blocks=event_proposal_blocks,
                          event_assignment_max_slab=(
                              args.event_max_dim
                              if args.event_all_assignments else
                              args.event_assignment_max_slab),
                          event_assignment_explore=(
                              args.event_assignment_explore),
                          event_assignment_weighting=(
                              args.event_assignment_weighting),
                          pair_flip_sweeps=args.pair_flips,
                          pair_flip_candidates=args.pair_flip_candidates,
                          pair_flip_blocks=pair_flip_blocks,
                          pair_assignment_explore=(
                              args.pair_assignment_explore),
                          pair_assignment_weighting=(
                              args.pair_assignment_weighting),
                          mass_matrix=args.mass_matrix,
                          device=args.hmc_device, verbose=(label == "main"))
        out["minutes"] = (time.time() - t0) / 60
        d = sampler_diagnostics(out, coordinate_labels=coordinate_labels)
        d["minutes"] = out["minutes"]
        d["obs_seed"] = seed
        print_diagnostics(label, d, dim)
        if not d["converged"]:
            # Keep the actual trajectories of every ranked failure.  Aggregate
            # R-hat/ESS records identify *where* a run failed but cannot tell
            # whether a few chains never switched, all chains drifted, or the
            # state alternated rapidly in short bursts.  Saving only the union
            # of the ranked coordinates is small enough for every failed probe
            # and avoids repeating hours of CUDA sampling merely to recover
            # that causal distinction.
            ranked = (d["worst_clean_coordinates"]
                      + d["worst_slab_coordinates"])
            ranked_idx = {int(r["index"]) for r in ranked}
            # A mode-jump failure is an event-level phenomenon.  Retaining
            # only the individually ranked dimensions hid the joint assignment
            # occupied by the other polygons of the same event (notably the
            # 11-coordinate IDN block).  Expand every implicated event so the
            # saved trace can distinguish an omitted assignment from a merely
            # sticky coordinate without repeating the GPU run.
            trace_idx_set = set(ranked_idx)
            for event_block in event_flip_blocks:
                members = {int(i) for i in event_block.tolist()}
                if members & ranked_idx:
                    trace_idx_set.update(members)
            trace_idx = sorted(trace_idx_set)
            trace_path = (OUTPUT_DIR
                          / f"rnpe_{args.name}_{label}_failed_traces.pt")
            torch.save({
                "pipeline": PIPELINE_TAG,
                "label": label,
                "indices": trace_idx,
                "ranked_indices": sorted(ranked_idx),
                "coordinate_labels": [coordinate_labels[i]
                                      for i in trace_idx],
                "s_chains": out["s_chains"][:, :, trace_idx],
                "z_resp_chains": out["z_resp_chains"][:, :, trace_idx],
                "log_prob": out["log_prob"],
                "step": out["step"],
                "accept": out["accept"],
                "divergences": out["divergences"],
            }, trace_path)
            d["failed_trace_file"] = trace_path.name
            print(f"saved ranked failed-chain traces to {trace_path.name}",
                  flush=True)
        return out, d

    # 3. p(x | y): no scientific output survives a failed convergence gate.
    main_out, diag = denoise(args.obs_seed, args.chains, "main")
    diagnostics_path = OUTPUT_DIR / f"rnpe_{args.name}_diagnostics.json"
    diagnostic_payload = {"pipeline": PIPELINE_TAG, "signature": signature,
                          "config": vars(args),
                          "flow_calibration": flow_calibration,
                          "main": diag}
    diagnostics_path.write_text(json.dumps(diagnostic_payload, indent=2))
    if not diag["converged"]:
        raise SystemExit(
            f"RNPE sampler did not converge; diagnostics written to "
            f"{diagnostics_path.name}. No flag or posterior artefacts were written. "
            "Inspect the ranked coordinate, responsibility-switch, per-chain "
            "acceptance, and divergence diagnostics before changing the "
            "configuration; do not scale --n-flip or --draws blindly. Cached "
            "neural networks will be reused.")

    z_prob = main_out["z_prob"]
    s_chains = main_out["s_chains"]
    s_samples = s_chains.reshape(-1, dim)
    y_total_deq, y_poly_deq, y, y_std = observed_x(args.obs_seed)

    stability = None
    z2 = None
    if args.stability:
        stability_chains = max(4, args.chains // 2)
        stability_out, stability_diag = denoise(
            args.obs_seed + 10000, stability_chains, "stability")
        diagnostic_payload["stability"] = stability_diag
        diagnostics_path.write_text(json.dumps(diagnostic_payload, indent=2))
        if not stability_diag["converged"]:
            raise SystemExit(
                "stability denoising did not converge; no scientific artefacts "
                f"were written. See {diagnostics_path.name}.")
        z2 = stability_out["z_prob"]
        k = min(20, dim)
        a = set(torch.topk(z_prob, k).indices.tolist())
        b = set(torch.topk(z2, k).indices.tolist())
        stability = {
            "top20_jaccard": len(a & b) / len(a | b),
            "correlation": float(torch.corrcoef(torch.stack([z_prob, z2]))[0, 1]),
            "max_abs_diff": float((z_prob - z2).abs().max()),
        }
        diagnostic_payload["flag_stability"] = stability
        diagnostics_path.write_text(json.dumps(diagnostic_payload, indent=2))
        print(f"flag stability: top-20 Jaccard {stability['top20_jaccard']:.3f}, "
              f"correlation {stability['correlation']:.3f}, max |delta P| "
              f"{stability['max_abs_diff']:.3f}")

    if args.denoise_only:
        print("DENOISE-ONLY CONVERGENCE GATE PASSED")
        return 0

    # Independent marginal OOD intervals on the original integer count scale.
    raw_bank = torch.cat([counts_from_log(total_raw[:, keep_total]),
                          counts_from_log(poly_raw[:, keep_poly])], dim=1)
    raw_obs = torch.cat([counts_from_log(y_total_raw[keep_total]),
                         counts_from_log(y_poly_raw[keep_poly])])
    q_lo = torch.zeros(dim)
    q_hi = torch.zeros(dim)
    q_deq = torch.zeros(dim)
    for k0 in range(0, n_bank, 8192):
        sl = slice(k0, min(k0 + 8192, n_bank))
        q_lo += (raw_bank[sl] < raw_obs).sum(0)
        q_hi += (raw_bank[sl] <= raw_obs).sum(0)
        q_deq += (x[sl] < y).sum(0)
    q_lo /= n_bank
    q_hi /= n_bank
    q_deq /= n_bank

    clean_log_mean = torch.zeros(dim)
    clean_count_mean = torch.zeros(dim)
    for k0 in range(0, s_samples.shape[0], 4096):
        clean = (s_samples[k0:k0 + 4096] * x_sd + x_mean)
        clean_log_mean += clean.sum(0)
        clean_count_mean += (clean.exp() - LOG_OFFSET).clamp_min(0).sum(0)
    clean_log_mean /= s_samples.shape[0]
    clean_count_mean /= s_samples.shape[0]

    # Coordinate metadata: event totals first, then non-empty polygons.
    train_events = [e for e in events if e.flag == "Train"]
    ev_names = [e.name for e in train_events]
    local_poly_index = []
    for e in train_events:
        local_poly_index.extend(range(e.n_poly))
    local_poly_index = torch.tensor(local_poly_index)[keep_poly]
    feat = all_polygon_features(events, "Train")[keep_poly]
    feat_col = {name: feat[:, i] for i, name in enumerate(POLY_FEATURE_NAMES)}

    kind = ["event_total"] * n_total + ["polygon"] * n_poly
    event_index = kept_total_events.tolist() + poly_event.tolist()
    polygon_index = [-1] * n_total + local_poly_index.tolist()
    eps = 1e-7
    p = z_prob.clamp(eps, 1 - eps)
    prior_log_odds = math.log(args.rho0) - math.log1p(-args.rho0)
    log_bf = torch.logit(p) - prior_log_odds
    rows = pd.DataFrame({
        "dim": np.arange(dim),
        "kind": kind,
        "event": [ev_names[i] for i in event_index],
        "event_index": event_index,
        "polygon_index": polygon_index,
        "observed_count": raw_obs.numpy(),
        "observed_log_deq": y.numpy(),
        "observed_std": y_std.numpy(),
        "z_prob": z_prob.numpy(),
        "rho0": args.rho0,
        "evidence_vs_prior": (z_prob > args.rho0).numpy(),
        "strong_flag": (z_prob > 0.5).numpy(),
        "log_bayes_factor": log_bf.numpy(),
        "bank_q_lo": q_lo.numpy(),
        "bank_q_hi": q_hi.numpy(),
        "bank_q_randomized": q_deq.numpy(),
        "clean_log_mean": clean_log_mean.numpy(),
        "clean_count_mean": clean_count_mean.numpy(),
        "observed_minus_clean": (raw_obs - clean_count_mean).numpy(),
    })
    for name in ("log_pop_total", "max_mmi", "mean_mmi_popw", "log_n_cells"):
        vals = np.full(dim, np.nan)
        vals[n_total:] = feat_col[name].numpy()
        rows[name] = vals
    if z2 is not None:
        rows["z_prob_stability"] = z2.numpy()
        rows["z_prob_abs_diff"] = (z_prob - z2).abs().numpy()
    rows = rows.sort_values("z_prob", ascending=False)
    rows.to_csv(OUTPUT_DIR / f"rnpe_{args.name}_zprob.csv", index=False)

    poly_rows = rows[rows.kind == "polygon"]
    large_poly = poly_rows.observed_count > 100
    large_z = float(poly_rows.loc[large_poly, "z_prob"].mean()) \
        if large_poly.any() else float("nan")
    other_z = float(poly_rows.loc[~large_poly, "z_prob"].mean()) \
        if (~large_poly).any() else float("nan")
    positive_shift = poly_rows.observed_minus_clean > 0
    shift_corr = float(np.corrcoef(poly_rows.observed_minus_clean,
                                  poly_rows.z_prob)[0, 1])
    event_flags = poly_rows.groupby(["event_index", "event"], as_index=False).agg(
        n_polygon=("dim", "size"),
        n_polygon_evidence=("evidence_vs_prior", "sum"),
        n_polygon_strong=("strong_flag", "sum"),
        max_polygon_z_prob=("z_prob", "max"),
        mean_polygon_z_prob=("z_prob", "mean"),
        polygon_observed_minus_clean_sum=("observed_minus_clean", "sum"),
        expected_misspecified_polygons=("z_prob", "sum"),
    )
    total_flags = rows[rows.kind == "event_total"][[
        "event_index", "event", "z_prob", "evidence_vs_prior",
        "strong_flag", "observed_minus_clean",
    ]].rename(columns={
        "z_prob": "total_z_prob",
        "evidence_vs_prior": "total_evidence",
        "strong_flag": "total_strong",
        "observed_minus_clean": "total_observed_minus_clean",
    })
    event_flags = event_flags.merge(
        total_flags, on=["event_index", "event"], how="left")
    event_flags["expected_misspecified_coordinates"] = (
        event_flags.expected_misspecified_polygons
        + event_flags.total_z_prob.fillna(0.0))
    event_flags["any_evidence"] = (
        (event_flags.n_polygon_evidence > 0)
        | event_flags.total_evidence.fillna(False))
    event_flags["any_strong"] = (
        (event_flags.n_polygon_strong > 0)
        | event_flags.total_strong.fillna(False))
    event_flags = event_flags.sort_values(
        ["any_strong", "expected_misspecified_coordinates",
         "max_polygon_z_prob"], ascending=False)
    event_flags.to_csv(OUTPUT_DIR / f"rnpe_{args.name}_event_flags.csv",
                       index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    plot_rows = rows.sort_values("dim")
    axes[0].scatter(plot_rows.dim, plot_rows.z_prob, s=8, alpha=0.7,
                    c=np.where(plot_rows.kind == "polygon", "tab:blue", "tab:orange"))
    axes[0].axhline(args.rho0, color="black", ls="--", lw=1,
                    label=f"prior rho={args.rho0:g}")
    axes[0].set(xlabel="direct-count coordinate", ylabel="P(misspecified | data)")
    axes[0].legend(fontsize=8)
    axes[1].scatter(rows.bank_q_randomized, rows.z_prob, s=10, alpha=0.65)
    axes[1].axhline(args.rho0, color="black", ls="--", lw=1)
    axes[1].set(xlabel="observation quantile in prior-predictive bank",
                ylabel="P(misspecified | data)")
    sc = axes[2].scatter(poly_rows.observed_minus_clean, poly_rows.z_prob,
                         c=np.log1p(poly_rows.observed_count), s=14, alpha=0.7,
                         cmap="viridis")
    axes[2].axhline(args.rho0, color="black", ls="--", lw=1)
    axes[2].axvline(0, color="grey", lw=1)
    axes[2].set(xlabel="observed count - posterior clean count",
                ylabel="polygon P(misspecified | data)")
    plt.colorbar(sc, ax=axes[2], label="log(1 + observed count)")
    fig.suptitle("Direct-count RNPE model criticism")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"rnpe_{args.name}_zprob.png", dpi=150)
    plt.close(fig)

    # 4. E_x|y q(theta|x), using the same direct polygon/event inputs.
    infer_dev = (torch.device(args.hmc_device) if args.hmc_device
                 else resolve_train_device())
    model.to(infer_dev).eval()
    torch.manual_seed(3)
    m_keep = min(300, s_samples.shape[0])
    selected = torch.randperm(s_samples.shape[0])[:m_keep]
    per_clean = max(1, math.ceil(args.post_samples / m_keep))

    def to_model_inputs(s_std: torch.Tensor):
        clean = s_std * x_sd + x_mean
        clean_poly = clean[n_total:]
        total = y_total_deq.clone()
        total[keep_total] = clean[:n_total]
        # Recreate the independently dequantised total expected by the
        # parameter NPE without duplicating it in the RNPE likelihood.  The
        # retained polygon identifies the integer clean count; fresh jitter
        # integrates the otherwise arbitrary total dequantisation nuisance.
        if len(dropped_total_events):
            implied = (clean_poly[dropped_total_polygons].exp()
                       - LOG_OFFSET).clamp_min(0).floor()
            total[dropped_total_events] = torch.log(
                implied + torch.rand_like(implied) + LOG_OFFSET)
        poly = y_poly_deq.clone()
        poly[keep_poly] = clean_poly
        return poly[None, :].to(infer_dev), total[None, :].to(infer_dev)

    post = []
    with torch.no_grad():
        for i in selected:
            pi, ti = to_model_inputs(s_samples[i])
            post.append(model.sample(per_clean, pi, ti).cpu())
        # The non-robust control uses the actually observed full inputs,
        # including their original independent dequantisation jitters.
        ypi = y_poly_deq[None, :].to(infer_dev)
        yti = y_total_deq[None, :].to(infer_dev)
        post_nonrobust = model.sample(args.post_samples, ypi, yti).cpu()
    post = torch.cat(post)[:args.post_samples]
    model.cpu()
    print(f"robust posterior: {post.shape[0]} draws; non-robust control: "
          f"{post_nonrobust.shape[0]}")

    top = rows.head(20)
    extra = [
        f"pipeline                          {PIPELINE_TAG}",
        f"bank                              {n_bank} sims",
        f"direct coordinates                {n_total} retained totals + {n_poly} polygons = {dim}",
        f"deduplicated event totals         {len(dropped_total_events)}",
        f"marginal flow held-out -log p(x)  {flow_val:.3f}",
        f"error model                       rho0={args.rho0:g}, spike={args.spike_sd:g}, slab={args.slab_scale:g}",
        f"evidence P(z=1|y) > rho0          {int((z_prob > args.rho0).sum())} of {dim}",
        f"strong flags P(z=1|y) > 0.5       {int((z_prob > 0.5).sum())} of {dim}",
        f"expected misspecified coords      {float(z_prob.sum()):.1f} of {dim}",
        f"polygon mean P, observed >100     {large_z:.3f} ({int(large_poly.sum())} polygons)",
        f"polygon mean P, observed <=100    {other_z:.3f}",
        f"corr(P, observed-clean count)     {shift_corr:+.3f}",
        f"evidence + positive clean shift   {int((poly_rows.evidence_vs_prior & positive_shift).sum())} polygons",
        f"R-hat clean/slab/logp max         {diag['rhat_s_max']:.4f} / {diag['rhat_z_max']:.4f} / {diag['rhat_log_prob']:.4f}",
        f"ESS clean/slab/logp min           {diag['ess_s_min']:.0f} / {diag['ess_z_min']:.0f} / {diag['ess_log_prob']:.0f}",
        f"divergences                       {diag['divergences']}",
        "convergence verdict               CONVERGED",
    ]
    if stability:
        extra.append(f"dequantisation stability          top20 Jaccard {stability['top20_jaccard']:.3f}, corr {stability['correlation']:.3f}")
    extra += ["", "most-flagged direct observations:"]
    for _, r in top.iterrows():
        loc = ("total" if r.kind == "event_total"
               else f"polygon {int(r.polygon_index)}")
        extra.append(
            f"  {r.event:24s} {loc:12s} P={r.z_prob:.3f} "
            f"BFlog={r.log_bayes_factor:+.2f} obs={r.observed_count:.0f} "
            f"clean={r.clean_count_mean:.1f} bank_q={r.bank_q_randomized:.4f}")

    metrics = finalize(
        args.name, post, setup, phase="6", n_pred=args.n_pred,
        header=("RNPE (Ward et al. 2022) on direct dequantised event-total and "
                "non-empty polygon counts. Historical phase6_rnpe6 outputs are "
                "invalid and are not reused."),
        extra_lines=extra)
    pd.DataFrame({"tensor": post_nonrobust.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"rnpe_{args.name}_nonrobust_posterior.parquet")
    result_meta = {**diagnostic_payload,
                   "predictive_device": str(setup.sim.device),
                   "n_evidence": int((z_prob > args.rho0).sum()),
                   "n_strong": int((z_prob > 0.5).sum()),
                   "expected_flags": float(z_prob.sum()),
                   "flow_best_val": flow_val,
                   "metrics": {k: float(v) for k, v in metrics.items()}}
    (OUTPUT_DIR / f"rnpe_{args.name}_meta.json").write_text(
        json.dumps(result_meta, indent=2))
    print(f"wrote phase6_{args.name}_zprob.csv, event_flags.csv, and valid "
          "posterior/predictive artefacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
