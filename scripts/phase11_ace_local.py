"""Phase 11 -- observation-local semi-amortised CRPS generalized Bayes.

The global J=4 ACE surrogate converged as an MCMC target but failed its
posterior-region direct-simulator gate (r=0.811, affine NRMSE=0.544).  This
controlled follow-up learns only

    theta -> sum_event mean_polygon CRPS(P_theta, x_o)

for the *real training-event observation*.  It is observation-specific
semi-amortisation, not a globally amortised method and not reusable for a new
observation.  A fixed design mixes the real-context ``npe_student`` posterior
with the Student-t prior.  Independent simulator streams generate training,
validation, high-J global/local truth, and final posterior-region truth.

No held-out/test-event outcome is read by a loss, design, tuning decision, or
release gate.  ``finalize`` is called only after all surrogate and inference gates
pass; that final call is the first evaluation of test-event outcomes.

Round-two refinement defaults to a Bayesian-optimization-style active design:
independent NPE/prior candidate pools are ranked by the round-one surrogate,
then spread across low-cost rank strata and transformed-parameter quantiles.
It is explicitly a label-acquisition rule, not posterior sampling.  Final
inference is always balance-heuristic deterministic-mixture importance
sampling and must pass ESS, maximum-weight, Hill-tail, and independent-
replicate posterior-summary stability gates.

Typical GPU run:
    python scripts/phase11_ace_local.py --sim-device cuda --device cuda

CPU-only implementation checks (no project data or checkpoint required):
    python scripts/phase11_ace_local.py --self-test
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from _phase5 import Setup, finalize
from npe_oddrin import ace, ace_local
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import load_model


OBSERVATION_CAVEAT = (
    "Observation-specific semi-amortised cost: valid only for this fixed "
    "real training-event x_o; it is not a globally amortised GBI method."
)


def _json_write(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, allow_nan=True))


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _label_metadata(labels: dict) -> dict:
    return {key: value for key, value in labels.items()
            if not isinstance(value, torch.Tensor)}


@torch.no_grad()
def sample_npe(model, setup, n: int, *, device, seed: int) -> torch.Tensor:
    torch.manual_seed(int(seed))
    model.to(device).eval()
    return model.sample(
        int(n), setup.poly_x_o.to(device),
        setup.event_x_o.to(device)).cpu()


def sample_prior(setup, n: int, *, seed: int) -> torch.Tensor:
    torch.manual_seed(int(seed))
    return setup.prior.sample(int(n))[:, :setup.dim].cpu()


def run_importance_replicates(npe_model, cost_model, setup, *, stage: str,
                              candidates: int, seed_base: int, args):
    """Run, gate, persist, and compare independent deterministic mixtures."""
    device = torch.device(args.device)
    npe_model.to(device).eval()
    cost_model.to(device).eval()
    with torch.no_grad():
        context = npe_model.embedding(
            setup.poly_x_o.to(device), setup.event_x_o.to(device))[0]

    def log_q(theta):
        expanded = context[None, :].expand(len(theta), -1)
        return npe_model.flow.log_prob(theta, expanded)

    def log_prior(theta):
        return ace_local.device_prior_log_prob(theta, setup.bounds)

    def cost(theta):
        return cost_model.total_cost(theta)

    n_npe = int(round(candidates * args.is_npe_fraction))
    n_prior = candidates - n_npe
    if min(n_npe, n_prior) < 1:
        raise ValueError("importance proposal needs at least one NPE and prior row")
    results, records, failures = [], [], []
    for replicate in range(args.is_replicates):
        q_seed = int(seed_base + 100 * replicate + 1)
        prior_seed = int(seed_base + 100 * replicate + 2)
        q_theta = sample_npe(
            npe_model, setup, n_npe, device=device, seed=q_seed)
        prior_theta = sample_prior(setup, n_prior, seed=prior_seed)
        result = ace_local.deterministic_mixture_importance(
            q_theta, prior_theta, log_q_fn=log_q,
            log_prior_fn=log_prior, cost_fn=cost, beta=args.beta,
            device=device, batch=args.is_eval_batch)
        result["diagnostics"].update(
            replicate=int(replicate), npe_sample_seed=q_seed,
            prior_sample_seed=prior_seed)
        replicate_failures = ace_local.importance_failures(
            result["diagnostics"], min_ess=args.is_min_ess,
            min_relative_ess=args.is_min_relative_ess,
            max_weight=args.is_max_weight, max_hill_k=args.is_max_hill_k,
            label=f"{stage} replicate {replicate}")
        result["diagnostics"]["gate_passed"] = not replicate_failures
        result["diagnostics"]["failures"] = replicate_failures
        artifact = CACHE_DIR / f"{args.name}_{stage}_is_rep{replicate}.pt"
        torch.save(result, artifact)
        records.append({"artifact": str(artifact),
                        **result["diagnostics"]})
        results.append(result)
        failures.extend(replicate_failures)
        print(f"{stage} IS replicate {replicate + 1}/{args.is_replicates}: "
              f"ESS {result['diagnostics']['ess']:.1f} "
              f"({result['diagnostics']['relative_ess']:.3%}), max w "
              f"{result['diagnostics']['max_weight']:.6f}, Hill k "
              f"{result['diagnostics']['hill_k']:.3f}", flush=True)

    stability = ace_local.importance_replicate_stability(
        results, setup.param_names,
        max_mean_z=args.is_max_mean_z,
        max_quantile_z=args.is_max_quantile_z)
    failures.extend([f"{stage}: {failure}"
                     for failure in stability["failures"]])
    combined = ace_local.combine_importance_results(results)
    combined_failures = ace_local.importance_failures(
        combined["diagnostics"], min_ess=args.is_min_ess * args.is_replicates,
        min_relative_ess=args.is_min_relative_ess,
        max_weight=args.is_max_weight, max_hill_k=args.is_max_hill_k,
        label=f"{stage} combined")
    combined["diagnostics"]["gate_passed"] = not combined_failures
    combined["diagnostics"]["failures"] = combined_failures
    failures.extend(combined_failures)
    combined_artifact = CACHE_DIR / f"{args.name}_{stage}_is_combined.pt"
    torch.save(combined, combined_artifact)
    record = {
        "engine": "deterministic_mixture_importance",
        "proposal": "alpha*q_npe(theta|x_o)+(1-alpha)*prior(theta)",
        "balance_heuristic": True,
        "candidate_rows_per_replicate": int(candidates),
        "npe_fraction_requested": float(args.is_npe_fraction),
        "replicates": records, "stability": stability,
        "combined": {"artifact": str(combined_artifact),
                     **combined["diagnostics"]},
        "gate_passed": not failures, "failures": failures,
    }
    return combined, record, failures


@torch.no_grad()
def run_active_candidate_design(npe_model, cost_model, setup, *, stage: str,
                                candidates: int, n_select: int,
                                npe_seed: int, prior_seed: int, args):
    """Select direct-label locations without constructing posterior weights.

    Train and validation call this separately with independent proposal and
    simulator seeds.  Selection sees only theta and the round-one surrogate;
    neither direct labels nor held-out/test outcomes are available here.
    """
    n_npe = int(round(candidates * args.active_npe_fraction))
    n_prior = candidates - n_npe
    if min(n_npe, n_prior) < 1:
        raise ValueError("active candidate pool needs NPE and prior rows")
    if n_select > candidates:
        raise ValueError("active selection cannot exceed its candidate pool")
    q_theta = sample_npe(
        npe_model, setup, n_npe, device=args.device, seed=npe_seed)
    prior_theta = sample_prior(setup, n_prior, seed=prior_seed)
    theta = torch.cat((q_theta, prior_theta))
    component = torch.cat((torch.ones(n_npe, dtype=torch.int8),
                           torch.zeros(n_prior, dtype=torch.int8)))
    surrogate, member_sd = ace_local.predict_cost(
        cost_model, theta, device=args.device, batch=args.is_eval_batch)
    transformed, _ = setup.transform.forward(theta)
    features = ((transformed - cost_model.z_mean.detach().cpu())
                / cost_model.z_std.detach().cpu())
    selected, selection = ace_local.diverse_low_cost_quantile_indices(
        torch.from_numpy(surrogate), features, n_select,
        low_fraction=args.active_low_fraction,
        n_cost_bins=args.active_cost_bins)
    selected_theta = theta[selected]
    selected_component = component[selected]
    artifact = CACHE_DIR / f"{args.name}_{stage}_active_candidates.pt"
    artifact_value = {
        "schema": "phase11_active_candidate_pool_v1",
        "theta": theta, "component": component,
        "surrogate_cost": torch.from_numpy(surrogate),
        "surrogate_member_sd": torch.from_numpy(member_sd),
        "standardized_transformed_theta": features,
        "selected_index": selected,
        "metadata": {
            "stage": stage, "npe_sample_seed": int(npe_seed),
            "prior_sample_seed": int(prior_seed),
            "selection": selection,
        },
    }
    torch.save(artifact_value, artifact)
    record = {
        "role": ("Bayesian-optimization-style active label refinement; "
                 "NOT posterior sampling"),
        "selection_uses": [
            "round-one surrogate cost", "standardized transformed theta"],
        "selection_does_not_use": [
            "importance weights", "direct simulator labels",
            "validation labels", "held-out/test outcomes"],
        "stage": stage, "candidate_rows": int(candidates),
        "npe_rows": int(n_npe), "prior_rows": int(n_prior),
        "npe_fraction_realized": float(n_npe / candidates),
        "npe_sample_seed": int(npe_seed),
        "prior_sample_seed": int(prior_seed),
        "theta_sha256": _tensor_sha256(theta),
        "npe_theta_sha256": _tensor_sha256(q_theta),
        "prior_theta_sha256": _tensor_sha256(prior_theta),
        "component_sha256": _tensor_sha256(component),
        "surrogate_cost_sha256": _tensor_sha256(
            torch.from_numpy(surrogate)),
        "member_sd_sha256": _tensor_sha256(torch.from_numpy(member_sd)),
        "features_sha256": _tensor_sha256(features),
        "selected_theta_sha256": _tensor_sha256(selected_theta),
        "selected_component_counts": {
            "npe": int((selected_component == 1).sum()),
            "prior": int((selected_component == 0).sum()),
        },
        "theta_min": theta.min(dim=0).values.tolist(),
        "theta_max": theta.max(dim=0).values.tolist(),
        "selected_theta_min": selected_theta.min(dim=0).values.tolist(),
        "selected_theta_max": selected_theta.max(dim=0).values.tolist(),
        "artifact": str(artifact), "selection": selection,
    }
    return selected_theta, record


def component_counts(n: int, local_fraction: float, *,
                     posterior_fraction: float = 0.0) -> dict[str, int]:
    n_posterior = int(round(n * posterior_fraction))
    remainder = n - n_posterior
    n_local = int(round(remainder * local_fraction))
    return {"adaptive_posterior": n_posterior,
            "local_npe": n_local,
            "global_prior": remainder - n_local}


def make_design(components: dict[str, torch.Tensor], *, shuffle_seed: int):
    names, values = [], []
    for name, theta in components.items():
        if len(theta) == 0:
            continue
        values.append(theta.cpu())
        names.extend([name] * len(theta))
    if not values:
        raise ValueError("empty theta design")
    theta = torch.cat(values)
    generator = torch.Generator().manual_seed(int(shuffle_seed))
    order = torch.randperm(len(theta), generator=generator)
    strata = np.asarray(names, dtype=object)[order.numpy()]
    return theta[order], strata, {
        "counts": {name: int(len(value)) for name, value in components.items()},
        "shuffle_seed": int(shuffle_seed),
        "theta_sha256": _tensor_sha256(theta[order]),
    }


def select_without_replacement(pool: torch.Tensor, n_train: int, n_val: int,
                               *, seed: int):
    needed = int(n_train + n_val)
    if needed > len(pool):
        raise ValueError(
            f"interim posterior has {len(pool)} rows but refinement needs "
            f"{needed}; increase --interim-samples")
    generator = torch.Generator().manual_seed(int(seed))
    index = torch.randperm(len(pool), generator=generator)[:needed]
    return pool[index[:n_train]], pool[index[n_train:]], {
        "seed": int(seed), "without_replacement": True,
        "source_rows": int(len(pool)), "selected_rows": needed,
        "selected_theta_sha256": _tensor_sha256(pool[index]),
    }


def records_by_stratum(model, theta, truth, strata, *, device) -> dict:
    surrogate, member_sd = ace_local.predict_cost(
        model, theta, device=device)
    truth_np = truth.double().numpy()
    records = {
        "overall": ace_local.validation_record(
            truth_np, surrogate, member_sd),
    }
    mapping = {"global": ("global_prior",), "local": ("local_npe",),
               "adaptive": ("adaptive_posterior", "active_low_cost")}
    for label, raw in mapping.items():
        mask = np.isin(strata, raw)
        if int(mask.sum()) >= 4:
            records[label] = ace_local.validation_record(
                truth_np[mask], surrogate[mask], member_sd[mask])
    return records


def record_failures(records: dict, args, *, require_adaptive=False,
                    proposal_stage=False) -> list[str]:
    failures = []
    local_min_r = (args.round1_local_min_r if proposal_stage
                   else args.local_min_r)
    local_max_nrmse = (args.round1_local_max_nrmse if proposal_stage
                       else args.local_max_nrmse)
    requested = [
        ("global", args.global_min_r, args.global_max_nrmse),
        ("local", local_min_r, local_max_nrmse),
    ]
    if require_adaptive:
        requested.append(
            ("adaptive", args.adaptive_min_r, args.adaptive_max_nrmse))
    for label, min_r, max_nrmse in requested:
        if label not in records:
            failures.append(f"{label}: fewer than four validation rows")
            continue
        failures.extend(ace_local.validation_failures(
            records[label], label=label, min_r=min_r,
            max_affine_nrmse=max_nrmse))
    return failures


def print_records(prefix: str, records: dict):
    for label, record in records.items():
        print(f"{prefix} {label:8s}: n={record['n']:4d}, "
              f"r={record['pearson_r']:.4f}, "
              f"rho={record['spearman_r']:.4f}, "
              f"slope={record['slope']:.4f}, "
              f"affine NRMSE={record['affine_nrmse']:.4f}", flush=True)


def fit_round(setup, theta_train, strata_train, theta_val, strata_val, *,
              round_index: int, train_seed: int, val_seed: int, args):
    train_labels = ace_local.simulate_cost_labels(
        setup.sim, theta_train, setup.poly_x_o,
        setup.poly_is_train, setup.ev_idx_tr, setup.n_ev,
        n_draws=args.train_j, simulator_batch=args.sim_batch,
        seed0=train_seed, score_device=args.device)
    val_labels = ace_local.simulate_cost_labels(
        setup.sim, theta_val, setup.poly_x_o,
        setup.poly_is_train, setup.ev_idx_tr, setup.n_ev,
        n_draws=args.val_j, simulator_batch=args.sim_batch,
        seed0=val_seed, score_device=args.device)
    torch.manual_seed(args.seed + 1000 * round_index)
    model = ace_local.LocalCostSurrogate(
        setup.dim, setup.transform, width=args.width, depth=args.depth,
        n_members=args.members, init_seed=args.seed + 1000 * round_index)
    start = time.time()
    history = ace_local.train_local_surrogate(
        model, theta_train, train_labels["cost"],
        theta_val, val_labels["cost"], device=args.device,
        batch=args.batch, lr=args.lr, max_epochs=args.epochs,
        patience=args.patience, seed=args.seed + 2000 * round_index)
    history["minutes"] = (time.time() - start) / 60
    records = records_by_stratum(
        model, theta_val, val_labels["cost"], strata_val,
        device=args.device)
    return model, {
        "round": int(round_index), "history": history,
        "train_design_counts": {
            name: int((strata_train == name).sum())
            for name in np.unique(strata_train)},
        "validation_design_counts": {
            name: int((strata_val == name).sum())
            for name in np.unique(strata_val)},
        "train_labels": _label_metadata(train_labels),
        "validation_labels": _label_metadata(val_labels),
        "validation": records,
    }, train_labels["cost"], val_labels["cost"]


def independent_truth_record(model, setup, theta, *, label: str,
                             seed: int, args):
    direct = ace_local.simulate_cost_labels(
        setup.sim, theta, setup.poly_x_o, setup.poly_is_train,
        setup.ev_idx_tr, setup.n_ev, n_draws=args.truth_j,
        simulator_batch=args.sim_batch, seed0=seed,
        score_device=args.device)
    surrogate, member_sd = ace_local.predict_cost(
        model, theta, device=args.device)
    record = ace_local.validation_record(
        direct["cost"].double().numpy(), surrogate, member_sd)
    record.update({
        "theta_sha256": _tensor_sha256(theta),
        "truth_cost": direct["cost"].double().tolist(),
        "surrogate_cost": surrogate.tolist(),
        "member_sd": member_sd.tolist(),
        "label_generation": _label_metadata(direct),
    })
    failures = ace_local.validation_failures(
        record, label=label,
        min_r=(args.global_min_r if label == "global_truth"
               else args.local_min_r),
        max_affine_nrmse=(args.global_max_nrmse if label == "global_truth"
                          else args.local_max_nrmse))
    if not args.cost_min_slope <= record["slope"] <= args.cost_max_slope:
        failures.append(
            f"{label}: slope {record['slope']:.4f} outside "
            f"[{args.cost_min_slope:.4f}, {args.cost_max_slope:.4f}]")
    return record, failures


def posterior_truth_record(model, setup, post, *, seed: int, args):
    surrogate_all, _ = ace_local.predict_cost(
        model, post, device=args.device)
    count = min(args.posterior_check_theta, len(post))
    order = np.argsort(surrogate_all)
    position = np.rint(np.linspace(0, len(order) - 1, count)).astype(int)
    selected_index = order[position]
    theta = post[selected_index]
    direct = ace_local.simulate_cost_labels(
        setup.sim, theta, setup.poly_x_o, setup.poly_is_train,
        setup.ev_idx_tr, setup.n_ev, n_draws=args.posterior_check_j,
        simulator_batch=args.sim_batch, seed0=seed,
        score_device=args.device)
    surrogate, member_sd = ace_local.predict_cost(
        model, theta, device=args.device)
    truth = direct["cost"].double().numpy()
    record = ace_local.validation_record(truth, surrogate, member_sd)
    record.update({
        "selection": "even final-posterior surrogate-cost quantiles",
        "selected_flat_indices": selected_index.tolist(),
        "selected_theta_sha256": _tensor_sha256(theta),
        "truth_cost": truth.tolist(),
        "surrogate_cost": surrogate.tolist(),
        "member_sd": member_sd.tolist(),
        "label_generation": _label_metadata(direct),
    })
    failures = ace_local.validation_failures(
        record, label="posterior_region",
        min_r=args.posterior_min_r,
        max_affine_nrmse=args.posterior_max_nrmse)
    if not args.cost_min_slope <= record["slope"] <= args.cost_max_slope:
        failures.append(
            f"posterior_region: slope {record['slope']:.4f} outside "
            f"[{args.cost_min_slope:.4f}, {args.cost_max_slope:.4f}]")
    return record, failures


def scatter_diagnostics(name: str, records: dict):
    available = [(key, value) for key, value in records.items()
                 if "truth_cost" in value]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available),
                             figsize=(5 * len(available), 4.5), squeeze=False)
    for ax, (label, record) in zip(axes[0], available):
        ax.scatter(record["truth_cost"], record["surrogate_cost"],
                   s=20, alpha=0.7)
        ax.set_xlabel("fresh high-J direct CRPS cost")
        ax.set_ylabel("local surrogate cost")
        ax.set_title(f"{label}: r={record['pearson_r']:.3f}, "
                     f"aNRMSE={record['affine_nrmse']:.3f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase11_{name}_costchecks.png", dpi=140)
    plt.close(fig)


def run_self_test():
    """CPU-only exact-label, regression, and sampler compatibility checks."""
    torch.manual_seed(4)
    draws = torch.randn(2, 4, 5)
    observation = torch.randn(2, 5)
    event_index = torch.tensor([0, 0, 1, 1, 1])
    got = ace_local.per_event_crps(draws, observation, event_index, 2)
    want = torch.empty_like(got)
    for b in range(2):
        for event in range(2):
            cols = torch.where(event_index == event)[0]
            scores = []
            for col in cols:
                x = draws[b, :, col]
                cross = (x - observation[b, col]).abs().mean()
                pair = torch.stack([
                    (x[i] - x[j]).abs() for i in range(4)
                    for j in range(i + 1, 4)]).mean()
                scores.append(cross - 0.5 * pair)
            want[b, event] = torch.stack(scores).mean()
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)

    class TinySimulator:
        device = torch.device("cpu")

        def simulate(self, theta, subset="All", seed=None):
            generator = torch.Generator().manual_seed(seed)
            noise = 0.1 * torch.randn(len(theta), 5, generator=generator)
            poly = theta[:, :1] + noise
            return {"poly": poly, "total": poly[:, :2]}

    label_smoke = ace_local.simulate_cost_labels(
        TinySimulator(), torch.linspace(0.1, 0.5, 5)[:, None],
        torch.zeros(5), torch.ones(5, dtype=torch.bool), event_index, 2,
        n_draws=4, simulator_batch=8, seed0=100, score_device="cpu")
    assert label_smoke["cost"].shape == (5,)
    assert label_smoke["chunk_seeds"] == [100, 102, 104]

    transform = ParamTransform(2, {0: (0.0, 1.0)})
    generator = torch.Generator().manual_seed(9)
    train_theta = torch.column_stack((
        torch.rand(320, generator=generator),
        2 * torch.rand(320, generator=generator) - 1))
    val_theta = torch.column_stack((
        torch.rand(96, generator=generator),
        2 * torch.rand(96, generator=generator) - 1))
    fn = lambda x: 0.3 + (x[:, 0] - 0.35) ** 2 + 0.4 * x[:, 1] ** 2
    model = ace_local.LocalCostSurrogate(
        2, transform, width=48, depth=2, n_members=2, init_seed=3)
    ace_local.train_local_surrogate(
        model, train_theta, fn(train_theta), val_theta, fn(val_theta),
        device="cpu", batch=64, max_epochs=120, patience=15,
        seed=5, verbose=False)
    prediction, spread = ace_local.predict_cost(model, val_theta, device="cpu")
    record = ace_local.validation_record(fn(val_theta).numpy(), prediction, spread)
    if record["pearson_r"] < 0.97 or record["affine_nrmse"] > 0.25:
        raise AssertionError(f"synthetic local regression failed: {record}")

    # Exact Gaussian target with a deterministic q/prior Gaussian-mixture
    # proposal.  This checks the balance denominator, posterior moments,
    # independent-replicate stability, and bit-repeatable sampling utilities.
    likelihood_sd, likelihood_mean = 0.7, 1.0
    posterior_var = 1.0 / (1.0 + 1.0 / likelihood_sd ** 2)
    posterior_mean = posterior_var * likelihood_mean / likelihood_sd ** 2
    proposal_sd = math.sqrt(posterior_var) * 1.25

    def gaussian_importance(seed):
        generator = torch.Generator().manual_seed(seed)
        q = posterior_mean + proposal_sd * torch.randn(
            14000, 1, generator=generator)
        prior = torch.randn(6000, 1, generator=generator)

        def log_normal(x, mean, sd):
            return (-0.5 * ((x[:, 0] - mean) / sd) ** 2
                    - math.log(sd) - 0.5 * math.log(2 * math.pi))

        return ace_local.deterministic_mixture_importance(
            q, prior,
            log_q_fn=lambda x: log_normal(x, posterior_mean, proposal_sd),
            log_prior_fn=lambda x: log_normal(x, 0.0, 1.0),
            cost_fn=lambda x: 0.5 * ((x[:, 0] - likelihood_mean)
                                     / likelihood_sd) ** 2,
            beta=1.0, device="cpu", batch=2048)

    importance_a = gaussian_importance(123)
    importance_repeat = gaussian_importance(123)
    importance_b = gaussian_importance(456)
    assert torch.equal(importance_a["theta"], importance_repeat["theta"])
    assert torch.equal(importance_a["log_weight"],
                       importance_repeat["log_weight"])
    weighted_mean = float((importance_a["theta"][:, 0]
                           * importance_a["normalized_weight"]).sum())
    weighted_var = float(((importance_a["theta"][:, 0] - weighted_mean) ** 2
                          * importance_a["normalized_weight"]).sum())
    if abs(weighted_mean - posterior_mean) > 0.025 \
            or abs(weighted_var - posterior_var) > 0.025:
        raise AssertionError(
            f"Gaussian-mixture IS moments wrong: mean={weighted_mean}, "
            f"variance={weighted_var}")
    stability = ace_local.importance_replicate_stability(
        [importance_a, importance_b], ["theta"],
        max_mean_z=0.10, max_quantile_z=0.15)
    if stability["failures"]:
        raise AssertionError(f"Gaussian IS replicate instability: {stability}")
    resample_a, _ = ace_local.systematic_resample(
        importance_a["normalized_weight"], 777, seed=88)
    resample_b, _ = ace_local.systematic_resample(
        importance_a["normalized_weight"], 777, seed=88)
    assert len(resample_a) == 777 and torch.equal(resample_a, resample_b)
    select_a, _ = ace_local.gumbel_topk_without_replacement(
        importance_a["log_normalized_weight"], 500, seed=91,
        shuffle_seed=92)
    select_b, _ = ace_local.gumbel_topk_without_replacement(
        importance_a["log_normalized_weight"], 500, seed=91,
        shuffle_seed=92)
    assert torch.equal(select_a, select_b) and select_a.unique().numel() == 500

    # Active acquisition is deterministic, unique, covers every requested
    # low-cost rank stratum, and cannot inspect truth labels by construction.
    active_generator = torch.Generator().manual_seed(999)
    active_cost = torch.randperm(400, generator=active_generator).double()
    active_features = torch.column_stack((
        torch.linspace(-3, 3, 400),
        torch.sin(torch.linspace(0, 9, 400)),
        torch.cos(torch.linspace(0, 7, 400))))
    active_a, active_meta = ace_local.diverse_low_cost_quantile_indices(
        active_cost, active_features, 64, low_fraction=0.25,
        n_cost_bins=8)
    active_b, active_meta_b = ace_local.diverse_low_cost_quantile_indices(
        active_cost, active_features, 64, low_fraction=0.25,
        n_cost_bins=8)
    assert torch.equal(active_a, active_b)
    assert active_a.unique().numel() == 64
    assert active_meta["covered_cost_bins"] == 8
    assert active_meta["selected_index_sha256"] \
        == active_meta_b["selected_index_sha256"]
    assert max(active_cost[active_a]) <= active_meta["low_cost_cutoff"]
    assert all(item["quota"] > 0 for item in active_meta["bins"])

    class TinyPrior:
        def sample(self, n):
            return torch.column_stack((torch.rand(n), torch.randn(n)))

    engine = ace.GBIPosterior(model, transform, prior=TinyPrior(), device="cpu")
    initial = torch.column_stack((torch.linspace(0.1, 0.9, 12),
                                  torch.linspace(-1.0, 1.0, 12)))
    result = engine.sample(
        engine.context(torch.zeros(1), torch.zeros(1)), 1.0,
        n_chains=4, n_samples=32,
        burn=8, thin=1, seed=11, initial_theta=initial,
        return_diagnostics=True)
    assert result["samples"].shape == (32, 2)
    assert result["chains"].shape == (4, 8, 2)
    assert result["initialization"]["source"] == "initial_theta"
    print("phase11_ace_local self-test PASS: exact CRPS, matched label "
          "simulation, exact Gaussian-mixture importance moments/repeatability, "
          "deterministic unique/stratified active acquisition, local regression "
          f"r={record['pearson_r']:.4f}, and ACE sampler compatibility")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU-only synthetic checks and exit")
    ap.add_argument("--name", default="npe_ace_local_t")
    ap.add_argument("--npe-model", default="npe_student")
    ap.add_argument("--seed", type=int, default=20260815)
    ap.add_argument("--sim-device", default="cuda")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="permit a non-CUDA production run (intended for smoke only)")
    ap.add_argument("--rounds", type=int, choices=[1, 2], default=2)
    ap.add_argument("--train-theta", type=int, default=4096)
    ap.add_argument("--val-theta", type=int, default=1024)
    ap.add_argument("--local-fraction", type=float, default=0.75)
    ap.add_argument("--round2-posterior-fraction",
                    "--round2-adaptive-fraction", type=float, default=0.50,
                    help="round-two adaptive-label share; the first spelling "
                         "is retained for compatibility and does not imply "
                         "posterior sampling in active mode")
    ap.add_argument("--train-j", type=int, default=16)
    ap.add_argument("--val-j", type=int, default=32)
    ap.add_argument("--truth-j", type=int, default=64)
    ap.add_argument("--truth-global", type=int, default=96)
    ap.add_argument("--truth-local", type=int, default=96)
    ap.add_argument("--posterior-check-theta", type=int, default=48)
    ap.add_argument("--posterior-check-j", type=int, default=64)
    ap.add_argument("--sim-batch", type=int, default=256)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--beta", type=float, default=1.0,
                    help="fixed generalized-posterior beta; no beta tuning")
    ap.add_argument("--inference-engine", choices=["importance", "mcmc"],
                    default="importance",
                    help="final engine; importance is mandatory for release "
                         "(mcmc is rejected, preventing a final-IS bypass)")
    ap.add_argument("--interim-design",
                    choices=["active", "importance", "mcmc"],
                    default="active",
                    help="round-two acquisition: active is a deterministic "
                         "low-surrogate-cost/diversity label design, not a "
                         "posterior; old IS/MCMC are audit paths")
    ap.add_argument("--active-npe-fraction", type=float, default=0.50,
                    help="NPE share in each independent active candidate pool")
    ap.add_argument("--active-train-candidates", type=int, default=32768)
    ap.add_argument("--active-val-candidates", type=int, default=16384)
    ap.add_argument("--active-low-fraction", type=float, default=0.20,
                    help="lowest round-one surrogate-cost fraction eligible "
                         "for deterministic diversity selection")
    ap.add_argument("--active-cost-bins", type=int, default=16,
                    help="cost-rank strata covered by active selection")
    ap.add_argument("--is-npe-fraction", type=float, default=0.80)
    ap.add_argument("--is-replicates", type=int, default=2)
    ap.add_argument("--is-interim-candidates", type=int, default=32768,
                    help="proposal rows per independent interim replicate")
    ap.add_argument("--is-final-candidates", type=int, default=65536,
                    help="proposal rows per independent final replicate")
    ap.add_argument("--is-eval-batch", type=int, default=4096)
    ap.add_argument("--is-min-ess", type=float, default=1000.0)
    ap.add_argument("--is-min-relative-ess", type=float, default=0.02)
    ap.add_argument("--is-max-weight", type=float, default=0.01)
    ap.add_argument("--is-max-hill-k", type=float, default=0.70,
                    help="hard Hill upper-tail-index gate (diagnostic, not PSIS)")
    ap.add_argument("--is-max-mean-z", type=float, default=0.15,
                    help="max replicate mean difference / pooled posterior SD")
    ap.add_argument("--is-max-quantile-z", type=float, default=0.25,
                    help="max replicate q10/q50/q90 difference / pooled SD")
    ap.add_argument("--interim-chains", type=int, default=32)
    ap.add_argument("--interim-samples", type=int, default=8192)
    ap.add_argument("--interim-burn", type=int, default=5000)
    ap.add_argument("--interim-thin", type=int, default=5)
    ap.add_argument("--interim-max-rhat", type=float, default=1.15)
    ap.add_argument("--interim-min-ess", type=float, default=50.0)
    ap.add_argument("--mcmc-chains", type=int, default=64)
    ap.add_argument("--post-samples", type=int, default=262144,
                    help="exact returned posterior count (4096/chain in MCMC mode)")
    ap.add_argument("--mcmc-burn", type=int, default=20000)
    ap.add_argument("--mcmc-thin", type=int, default=5)
    ap.add_argument("--mcmc-max-rhat", type=float, default=1.05)
    ap.add_argument("--mcmc-min-ess", type=float, default=400.0)
    ap.add_argument("--mcmc-warn-ess", type=float, default=1000.0)
    ap.add_argument("--global-min-r", type=float, default=0.95)
    ap.add_argument("--global-max-nrmse", type=float, default=0.35)
    ap.add_argument("--round1-local-min-r", type=float, default=0.80,
                    help="proposal-only local gate before adaptive refinement; "
                         "cannot release results")
    ap.add_argument("--round1-local-max-nrmse", type=float, default=0.60,
                    help="proposal-only local gate before adaptive refinement; "
                         "final gates remain stricter")
    ap.add_argument("--local-min-r", type=float, default=0.90)
    ap.add_argument("--local-max-nrmse", type=float, default=0.35)
    ap.add_argument("--adaptive-min-r", type=float, default=0.90)
    ap.add_argument("--adaptive-max-nrmse", type=float, default=0.35)
    ap.add_argument("--posterior-min-r", type=float, default=0.90)
    ap.add_argument("--posterior-max-nrmse", type=float, default=0.35)
    ap.add_argument("--cost-min-slope", type=float, default=0.80,
                    help="fixed beta requires direct->surrogate scale fidelity")
    ap.add_argument("--cost-max-slope", type=float, default=1.20)
    ap.add_argument("--n-pred", type=int, default=1000)
    return ap


def main():
    args = parser().parse_args()
    if args.self_test:
        run_self_test()
        return
    if not 0.0 < args.local_fraction < 1.0:
        raise SystemExit("--local-fraction must lie strictly between zero and one")
    if not 0.0 <= args.round2_posterior_fraction < 1.0:
        raise SystemExit("--round2-adaptive-fraction must be in [0,1)")
    if args.rounds == 2 and args.round2_posterior_fraction <= 0.0:
        raise SystemExit("two refinement rounds require a positive adaptive fraction")
    if min(args.train_j, args.val_j, args.truth_j,
           args.posterior_check_j) < 2:
        raise SystemExit("every CRPS ensemble size J must be at least two")
    if args.val_j <= args.train_j or args.truth_j <= args.val_j:
        raise SystemExit("require train-j < val-j < truth-j")
    if args.posterior_check_j < args.truth_j:
        raise SystemExit("--posterior-check-j must be at least --truth-j")
    if min(args.train_theta, args.val_theta, args.truth_global,
           args.truth_local, args.posterior_check_theta) < 4:
        raise SystemExit("every design/truth stratum needs at least four rows")
    if args.beta <= 0:
        raise SystemExit("--beta must be positive")
    if not 0 < args.cost_min_slope < args.cost_max_slope:
        raise SystemExit("require 0 < --cost-min-slope < --cost-max-slope")
    if not 0 < args.round1_local_min_r <= args.local_min_r:
        raise SystemExit("require 0 < --round1-local-min-r <= --local-min-r")
    if args.round1_local_max_nrmse < args.local_max_nrmse:
        raise SystemExit(
            "--round1-local-max-nrmse cannot be stricter than the final "
            "--local-max-nrmse")
    if args.post_samples < 1:
        raise SystemExit("--post-samples must be positive")
    if args.inference_engine != "importance":
        raise SystemExit(
            "final deterministic-mixture importance sampling is mandatory; "
            "--inference-engine mcmc cannot bypass the final IS gates. Use "
            "--interim-design mcmc only for an audit refinement path.")
    if not 0 < args.is_npe_fraction < 1:
        raise SystemExit("--is-npe-fraction must lie strictly in (0,1)")
    if args.is_replicates < 2:
        raise SystemExit("importance inference requires >=2 replicates")
    importance_counts = [args.is_final_candidates, args.is_eval_batch]
    if args.interim_design == "importance":
        importance_counts.append(args.is_interim_candidates)
    if min(importance_counts) < 2:
        raise SystemExit("importance candidate/batch counts are too small")
    if args.is_min_ess <= 0 or not 0 < args.is_min_relative_ess <= 1:
        raise SystemExit("invalid importance ESS thresholds")
    if not 0 < args.is_max_weight <= 1 or args.is_max_hill_k <= 0:
        raise SystemExit("invalid importance max-weight/Hill thresholds")
    if args.rounds == 2 and args.interim_design == "mcmc" \
            and (args.interim_samples < 8
                 or args.interim_samples // args.interim_chains < 4):
        raise SystemExit("interim MCMC needs at least four draws per chain")
    if args.interim_design == "active":
        if not 0 < args.active_npe_fraction < 1:
            raise SystemExit("--active-npe-fraction must lie strictly in (0,1)")
        if not 0 < args.active_low_fraction <= 1:
            raise SystemExit("--active-low-fraction must lie in (0,1]")
        if min(args.active_train_candidates, args.active_val_candidates,
               args.active_cost_bins) < 1:
            raise SystemExit("active candidate/bin counts must be positive")

    os.environ["ODDRIN_SIM_DEVICE"] = args.sim_device
    os.environ["ODDRIN_TRAIN_DEVICE"] = args.device
    setup = Setup(variant="t", load_bank=False)
    if not args.allow_cpu and (setup.sim.device.type != "cuda"
                               or torch.device(args.device).type != "cuda"):
        raise RuntimeError(
            "production phase11_ace_local requires CUDA simulation and scoring; "
            "use --allow-cpu only for a deliberate smoke run")

    meta_path = OUTPUT_DIR / f"phase11_{args.name}_meta.json"
    checkpoint_path = CACHE_DIR / f"{args.name}_cost.pt"
    metadata = {
        "method": "observation-local semi-amortised plain CRPS generalized Bayes",
        "caveat": OBSERVATION_CAVEAT,
        "variant": "t", "npe_design_model": args.npe_model,
        "fixed_beta": float(args.beta),
        "arguments": vars(args),
        "observation": {
            "uses_train_events_only": True,
            "polygon_sha256": _tensor_sha256(setup.poly_x_o),
            "event_total_sha256_context_only": _tensor_sha256(setup.event_x_o),
            "n_train_events": int(setup.n_ev),
            "n_train_polygons": int(setup.poly_x_o.shape[1]),
        },
        "test_data_policy": {
            "used_for_training": False, "used_for_tuning": False,
            "used_for_release_gates": False,
            "first_used_by_finalize_after_all_gates": True,
        },
        "seeds": {}, "designs": {}, "rounds": [], "failures": [],
    }

    npe_path = CACHE_DIR / f"{args.npe_model}.pt"
    if not npe_path.exists():
        raise FileNotFoundError(f"required Student-t NPE checkpoint not found: {npe_path}")
    npe_ckpt = torch.load(npe_path, map_location="cpu", weights_only=True)
    if int(npe_ckpt["hparams"]["dim"]) != setup.dim:
        raise ValueError(
            f"{args.npe_model} has dimension {npe_ckpt['hparams']['dim']}; "
            f"plain Student-t design requires {setup.dim}")
    checkpoint_bounds = {
        int(key): (float(value[0]), float(value[1]))
        for key, value in npe_ckpt["bounds"].items()}
    expected_bounds = {
        int(key): (float(value[0]), float(value[1]))
        for key, value in setup.bounds.items()}
    bounds_match = (checkpoint_bounds.keys() == expected_bounds.keys()
                    and all(np.allclose(checkpoint_bounds[key],
                                        expected_bounds[key], rtol=0, atol=1e-6)
                            for key in expected_bounds))
    if not bounds_match:
        raise ValueError(
            f"{args.npe_model} parameter support is not the plain Student-t "
            "support; refusing it as a local-design proposal")
    if npe_ckpt.get("subset") != "Train" or not npe_ckpt.get("use_poly", False):
        raise ValueError(
            f"{args.npe_model} must be a Train-event polygon-conditioned NPE")
    npe_model = load_model(setup.events, args.npe_model)
    metadata["npe_checkpoint"] = {
        "path": str(npe_path),
        "state_file_sha256": hashlib.sha256(npe_path.read_bytes()).hexdigest(),
        "dimension": int(npe_ckpt["hparams"]["dim"]),
        "bounds": checkpoint_bounds,
        "subset": npe_ckpt.get("subset"),
        "use_poly": bool(npe_ckpt.get("use_poly", False)),
        "declared_variant": npe_ckpt.get("meta", {}).get("variant"),
        "n_sims": npe_ckpt.get("meta", {}).get("n_sims"),
    }

    seed = args.seed
    seed_map = {
        "npe_r1_train": seed + 101, "prior_r1_train": seed + 102,
        "shuffle_r1_train": seed + 103,
        "npe_r1_val": seed + 111, "prior_r1_val": seed + 112,
        "shuffle_r1_val": seed + 113,
        "labels_r1_train": seed + 1_000_000,
        "labels_r1_val": seed + 2_000_000,
        "npe_r2_train": seed + 201, "prior_r2_train": seed + 202,
        "shuffle_r2_train": seed + 203,
        "npe_r2_val": seed + 211, "prior_r2_val": seed + 212,
        "shuffle_r2_val": seed + 213,
        "labels_r2_train": seed + 3_000_000,
        "labels_r2_val": seed + 4_000_000,
        "adaptive_select": seed + 301,
        "npe_initial_pool": seed + 401,
        "npe_truth_local": seed + 501,
        "prior_truth_global": seed + 502,
        "labels_truth_global": seed + 5_000_000,
        "labels_truth_local": seed + 6_000_000,
        "interim_mcmc": seed + 601,
        "final_mcmc": seed + 602,
        "labels_posterior": seed + 7_000_000,
        "interim_importance": seed + 8_000_000,
        "final_importance": seed + 9_000_000,
        "adaptive_gumbel": seed + 10_000_000,
        "adaptive_shuffle": seed + 10_100_000,
        "final_systematic_resample": seed + 11_000_000,
        "active_train_npe": seed + 12_000_001,
        "active_train_prior": seed + 12_000_002,
        "active_val_npe": seed + 13_000_001,
        "active_val_prior": seed + 13_000_002,
    }
    metadata["seeds"] = seed_map

    r1_train_counts = component_counts(
        args.train_theta, args.local_fraction)
    r1_val_counts = component_counts(args.val_theta, args.local_fraction)
    if min(r1_train_counts["local_npe"], r1_train_counts["global_prior"],
           r1_val_counts["local_npe"], r1_val_counts["global_prior"]) < 4:
        raise SystemExit("round-1 local/global mixture needs >=4 rows per stratum")
    r1_train, r1_train_strata, design = make_design({
        "local_npe": sample_npe(
            npe_model, setup, r1_train_counts["local_npe"],
            device=args.device, seed=seed_map["npe_r1_train"]),
        "global_prior": sample_prior(
            setup, r1_train_counts["global_prior"],
            seed=seed_map["prior_r1_train"]),
    }, shuffle_seed=seed_map["shuffle_r1_train"])
    metadata["designs"]["round1_train"] = design
    r1_val, r1_val_strata, design = make_design({
        "local_npe": sample_npe(
            npe_model, setup, r1_val_counts["local_npe"],
            device=args.device, seed=seed_map["npe_r1_val"]),
        "global_prior": sample_prior(
            setup, r1_val_counts["global_prior"],
            seed=seed_map["prior_r1_val"]),
    }, shuffle_seed=seed_map["shuffle_r1_val"])
    metadata["designs"]["round1_validation"] = design

    # Draw every NPE-only pool before fitting the local network, so the large
    # NPE can leave GPU memory during simulator labeling and surrogate fitting.
    init_rows = 4 * max(args.mcmc_chains, args.interim_chains)
    initial_pool = sample_npe(
        npe_model, setup, init_rows, device=args.device,
        seed=seed_map["npe_initial_pool"])
    truth_local_theta = sample_npe(
        npe_model, setup, args.truth_local, device=args.device,
        seed=seed_map["npe_truth_local"])
    r2_npe = {}
    r2_counts_train = component_counts(
        args.train_theta, args.local_fraction,
        posterior_fraction=args.round2_posterior_fraction)
    r2_counts_val = component_counts(
        args.val_theta, args.local_fraction,
        posterior_fraction=args.round2_posterior_fraction)
    if args.rounds == 2:
        required_counts = [
            r2_counts_train[name] for name in
            ("adaptive_posterior", "local_npe", "global_prior")]
        required_counts += [
            r2_counts_val[name] for name in
            ("adaptive_posterior", "local_npe", "global_prior")]
        if min(required_counts) < 4:
            raise SystemExit(
                "round-2 adaptive/local/global mixture needs >=4 rows per stratum")
        if args.interim_design == "active":
            if r2_counts_train["adaptive_posterior"] \
                    > args.active_train_candidates:
                raise SystemExit(
                    "active train candidate pool is smaller than its design")
            if r2_counts_val["adaptive_posterior"] \
                    > args.active_val_candidates:
                raise SystemExit(
                    "active validation candidate pool is smaller than its design")
        else:
            adaptive_available = (
                args.interim_samples if args.interim_design == "mcmc"
                else args.is_interim_candidates * args.is_replicates)
            if (r2_counts_train["adaptive_posterior"]
                    + r2_counts_val["adaptive_posterior"]
                    > adaptive_available):
                raise SystemExit(
                    "interim inference pool is smaller than the unique "
                    "adaptive design")
        r2_npe["train"] = sample_npe(
            npe_model, setup, r2_counts_train["local_npe"],
            device=args.device, seed=seed_map["npe_r2_train"])
        r2_npe["val"] = sample_npe(
            npe_model, setup, r2_counts_val["local_npe"],
            device=args.device, seed=seed_map["npe_r2_val"])
    npe_model.cpu()
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()

    print(OBSERVATION_CAVEAT, flush=True)
    model, round_record, r1_train_cost, _ = fit_round(
        setup, r1_train, r1_train_strata, r1_val, r1_val_strata,
        round_index=1, train_seed=seed_map["labels_r1_train"],
        val_seed=seed_map["labels_r1_val"], args=args)
    metadata["rounds"].append(round_record)
    print_records("round 1 validation", round_record["validation"])
    # Round 1 is only a proposal mechanism for the adaptive design.  It has a
    # finite reliability gate, but cannot release a posterior.  Round 2 and
    # the independent high-J/posterior checks below retain the strict gates.
    failures = record_failures(
        round_record["validation"], args, proposal_stage=args.rounds == 2)
    if failures:
        metadata["failures"] = failures
        _json_write(meta_path, metadata)
        raise RuntimeError("round-1 independent validation gate failed: "
                           + "; ".join(failures))

    if args.rounds == 2:
        if args.interim_design == "active":
            adaptive_component_name = "active_low_cost"
            adaptive_train, train_selection = run_active_candidate_design(
                npe_model, model, setup, stage="active_train",
                candidates=args.active_train_candidates,
                n_select=r2_counts_train["adaptive_posterior"],
                npe_seed=seed_map["active_train_npe"],
                prior_seed=seed_map["active_train_prior"], args=args)
            adaptive_val, val_selection = run_active_candidate_design(
                npe_model, model, setup, stage="active_validation",
                candidates=args.active_val_candidates,
                n_select=r2_counts_val["adaptive_posterior"],
                npe_seed=seed_map["active_val_npe"],
                prior_seed=seed_map["active_val_prior"], args=args)
            selected_union = torch.cat((adaptive_train, adaptive_val))
            no_exact_overlap = bool(
                selected_union.unique(dim=0).shape[0] == len(selected_union))
            if not no_exact_overlap:
                raise RuntimeError(
                    "independent active train/validation selections overlap")
            selection_meta = {
                "method": ("Bayesian-optimization-style active refinement; "
                           "NOT posterior sampling"),
                "train": train_selection, "validation": val_selection,
                "leakage_review": {
                    "independent_train_validation_candidate_pools": True,
                    "independent_proposal_seeds": True,
                    "train_direct_label_seed":
                        int(seed_map["labels_r2_train"]),
                    "validation_direct_label_seed":
                        int(seed_map["labels_r2_val"]),
                    "selected_theta_exact_overlap": False,
                    "selection_uses_only_round1_surrogate_and_theta": True,
                    "selection_uses_importance_weights": False,
                    "selection_uses_direct_or_validation_labels": False,
                    "selection_uses_test_outcomes": False,
                    "direct_label_streams_are_independent": True,
                },
                "selected_union_sha256": _tensor_sha256(selected_union),
            }
        elif args.interim_design == "importance":
            adaptive_component_name = "adaptive_posterior"
            interim_pool, interim_record, interim_failures = \
                run_importance_replicates(
                    npe_model, model, setup, stage="interim",
                    candidates=args.is_interim_candidates,
                    seed_base=seed_map["interim_importance"], args=args)
            metadata["interim_importance"] = interim_record
            if interim_failures:
                metadata["failures"] = interim_failures
                _json_write(meta_path, metadata)
                raise RuntimeError(
                    "interim importance proposal is unreliable: "
                    + "; ".join(interim_failures))
            n_adaptive = (r2_counts_train["adaptive_posterior"]
                          + r2_counts_val["adaptive_posterior"])
            selected, selection_meta = \
                ace_local.gumbel_topk_without_replacement(
                    interim_pool["log_normalized_weight"], n_adaptive,
                    seed=seed_map["adaptive_gumbel"],
                    shuffle_seed=seed_map["adaptive_shuffle"])
            n_train_adaptive = r2_counts_train["adaptive_posterior"]
            adaptive_train = interim_pool["theta"][
                selected[:n_train_adaptive]]
            adaptive_val = interim_pool["theta"][
                selected[n_train_adaptive:]]
            selection_meta.update({
                "train_rows": int(len(adaptive_train)),
                "validation_rows": int(len(adaptive_val)),
                "selected_theta_sha256": _tensor_sha256(
                    interim_pool["theta"][selected]),
            })
        else:
            adaptive_component_name = "adaptive_posterior"
            interim_engine = ace.GBIPosterior(
                model, setup.transform, prior=setup.prior, device=args.device)
            interim = interim_engine.sample(
                interim_engine.context(setup.poly_x_o, setup.event_x_o),
                args.beta, n_chains=args.interim_chains,
                n_samples=args.interim_samples, burn=args.interim_burn,
                thin=args.interim_thin, seed=seed_map["interim_mcmc"],
                initial_theta=initial_pool, return_diagnostics=True)
            interim_diag = ace_local.mcmc_diagnostic_record(
                interim, setup.param_names, max_rhat=args.interim_max_rhat,
                min_ess=args.interim_min_ess,
                warn_ess=max(args.interim_min_ess, 200))
            metadata["interim_mcmc"] = interim_diag
            if interim_diag["failures"]:
                metadata["failures"] = [
                    "interim MCMC: " + failure
                    for failure in interim_diag["failures"]]
                _json_write(meta_path, metadata)
                raise RuntimeError("interim posterior support is unreliable: "
                                   + "; ".join(interim_diag["failures"]))
            adaptive_train, adaptive_val, selection_meta = \
                select_without_replacement(
                    interim["samples"],
                    r2_counts_train["adaptive_posterior"],
                    r2_counts_val["adaptive_posterior"],
                    seed=seed_map["adaptive_select"])
        # Candidate generation/evaluation puts the NPE back on the requested
        # device.  Release it before direct simulator labeling and retraining.
        npe_model.cpu()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
        metadata["designs"]["adaptive_selection"] = selection_meta
        r2_train, r2_train_strata, design = make_design({
            adaptive_component_name: adaptive_train,
            "local_npe": r2_npe["train"],
            "global_prior": sample_prior(
                setup, r2_counts_train["global_prior"],
                seed=seed_map["prior_r2_train"]),
        }, shuffle_seed=seed_map["shuffle_r2_train"])
        metadata["designs"]["round2_train"] = design
        r2_val, r2_val_strata, design = make_design({
            adaptive_component_name: adaptive_val,
            "local_npe": r2_npe["val"],
            "global_prior": sample_prior(
                setup, r2_counts_val["global_prior"],
                seed=seed_map["prior_r2_val"]),
        }, shuffle_seed=seed_map["shuffle_r2_val"])
        metadata["designs"]["round2_validation"] = design

        # The refinement augments rather than replaces round 1: retaining the
        # original global/local design limits catastrophic extrapolation while
        # the fresh adaptive component resolves the exploited posterior basin.
        r2_labels = ace_local.simulate_cost_labels(
            setup.sim, r2_train, setup.poly_x_o, setup.poly_is_train,
            setup.ev_idx_tr, setup.n_ev, n_draws=args.train_j,
            simulator_batch=args.sim_batch,
            seed0=seed_map["labels_r2_train"], score_device=args.device)
        r2_val_labels = ace_local.simulate_cost_labels(
            setup.sim, r2_val, setup.poly_x_o, setup.poly_is_train,
            setup.ev_idx_tr, setup.n_ev, n_draws=args.val_j,
            simulator_batch=args.sim_batch,
            seed0=seed_map["labels_r2_val"], score_device=args.device)
        final_train_theta = torch.cat((r1_train, r2_train))
        final_train_cost = torch.cat((r1_train_cost, r2_labels["cost"]))
        torch.manual_seed(seed + 2000)
        model = ace_local.LocalCostSurrogate(
            setup.dim, setup.transform, width=args.width, depth=args.depth,
            n_members=args.members, init_seed=seed + 2000)
        start = time.time()
        history = ace_local.train_local_surrogate(
            model, final_train_theta, final_train_cost,
            r2_val, r2_val_labels["cost"], device=args.device,
            batch=args.batch, lr=args.lr, max_epochs=args.epochs,
            patience=args.patience, seed=seed + 4000)
        history["minutes"] = (time.time() - start) / 60
        records = records_by_stratum(
            model, r2_val, r2_val_labels["cost"], r2_val_strata,
            device=args.device)
        round_record = {
            "round": 2, "history": history,
            "augmentation": (
                "round1 train union fresh round2 active low-cost mixture"
                if adaptive_component_name == "active_low_cost" else
                "round1 train union fresh round2 posterior-based mixture"),
            "train_design_counts": {
                "round1_rows": int(len(r1_train)),
                **{name: int((r2_train_strata == name).sum())
                   for name in np.unique(r2_train_strata)}},
            "validation_design_counts": {
                name: int((r2_val_strata == name).sum())
                for name in np.unique(r2_val_strata)},
            "train_labels": _label_metadata(r2_labels),
            "validation_labels": _label_metadata(r2_val_labels),
            "validation": records,
        }
        metadata["rounds"].append(round_record)
        print_records("round 2 validation", records)
        failures = record_failures(records, args, require_adaptive=True)
        if failures:
            metadata["failures"] = failures
            _json_write(meta_path, metadata)
            raise RuntimeError("round-2 validation gate failed: "
                               + "; ".join(failures))

    truth_global_theta = sample_prior(
        setup, args.truth_global, seed=seed_map["prior_truth_global"])
    global_truth, global_failures = independent_truth_record(
        model, setup, truth_global_theta, label="global_truth",
        seed=seed_map["labels_truth_global"], args=args)
    local_truth, local_failures = independent_truth_record(
        model, setup, truth_local_theta, label="local_truth",
        seed=seed_map["labels_truth_local"], args=args)
    metadata["independent_high_j_truth"] = {
        "global": global_truth, "local": local_truth,
        "strictly_unused_for_training_or_early_stopping": True,
    }
    print_records("independent truth", {
        "global": global_truth, "local": local_truth})
    failures = global_failures + local_failures
    if failures:
        metadata["failures"] = failures
        _json_write(meta_path, metadata)
        raise RuntimeError("independent high-J truth gate failed: "
                           + "; ".join(failures))

    checkpoint = {
        "state": model.cpu().state_dict(), "config": model.config(),
        "bounds": setup.bounds, "metadata": {
            "caveat": OBSERVATION_CAVEAT,
            "observation_polygon_sha256":
                metadata["observation"]["polygon_sha256"],
            "fixed_beta": float(args.beta), "rounds": int(args.rounds),
            "interim_design": args.interim_design,
            "global_truth": global_truth, "local_truth": local_truth,
        },
    }
    torch.save(checkpoint, checkpoint_path)
    model.to(args.device).eval()
    metadata["surrogate_checkpoint"] = str(checkpoint_path)

    if args.inference_engine == "importance":
        final_pool, final_diag, final_failures = run_importance_replicates(
            npe_model, model, setup, stage="final",
            candidates=args.is_final_candidates,
            seed_base=seed_map["final_importance"], args=args)
        metadata["final_importance"] = final_diag
        if final_failures:
            metadata["failures"] = final_failures
            _json_write(meta_path, metadata)
            raise RuntimeError("final importance inference gate failed: "
                               + "; ".join(final_failures))
        resample_index, resample_meta = ace_local.systematic_resample(
            final_pool["normalized_weight"], args.post_samples,
            seed=seed_map["final_systematic_resample"])
        post = final_pool["theta"][resample_index]
        if len(post) != args.post_samples:
            raise RuntimeError("systematic resampling violated exact count")
        final_diag["resampling"] = resample_meta
        final_diag["returned_draws"] = int(len(post))
        metadata["final_importance"] = final_diag
    else:
        final_engine = ace.GBIPosterior(
            model, setup.transform, prior=setup.prior, device=args.device)
        final = final_engine.sample(
            final_engine.context(setup.poly_x_o, setup.event_x_o), args.beta,
            n_chains=args.mcmc_chains, n_samples=args.post_samples,
            burn=args.mcmc_burn, thin=args.mcmc_thin,
            seed=seed_map["final_mcmc"], initial_theta=initial_pool,
            return_diagnostics=True)
        final_diag = ace_local.mcmc_diagnostic_record(
            final, setup.param_names, max_rhat=args.mcmc_max_rhat,
            min_ess=args.mcmc_min_ess, warn_ess=args.mcmc_warn_ess)
        metadata["final_mcmc"] = final_diag
        if final_diag["failures"]:
            metadata["failures"] = [
                "final MCMC: " + failure for failure in final_diag["failures"]]
            _json_write(meta_path, metadata)
            raise RuntimeError("final MCMC convergence gate failed: "
                               + "; ".join(final_diag["failures"]))
        post = final["samples"]
    posterior_truth, posterior_failures = posterior_truth_record(
        model, setup, post, seed=seed_map["labels_posterior"], args=args)
    metadata["posterior_region_truth"] = posterior_truth
    print_records("final direct", {"posterior": posterior_truth})
    if posterior_failures:
        metadata["failures"] = posterior_failures
        _json_write(meta_path, metadata)
        raise RuntimeError("posterior-region exploitation gate failed: "
                           + "; ".join(posterior_failures))

    metadata["all_release_gates_passed"] = True
    metadata["failures"] = []
    _json_write(meta_path, metadata)
    scatter_diagnostics(args.name, {
        "global": global_truth, "local": local_truth,
        "posterior": posterior_truth})

    if args.inference_engine == "importance":
        importance_summary = final_diag["combined"]
        inference_extra = [
            "Inference engine                       deterministic-mixture IS",
            f"IS proposal NPE/prior                 "
            f"{args.is_npe_fraction:.3f} / {1-args.is_npe_fraction:.3f}",
            f"IS independent replicates             {args.is_replicates}",
            f"IS combined ESS / relative ESS        "
            f"{importance_summary['ess']:.1f} / "
            f"{importance_summary['relative_ess']:.4f}",
            f"IS max weight / Hill tail index       "
            f"{importance_summary['max_weight']:.6f} / "
            f"{importance_summary['hill_k']:.4f}",
            f"IS replicate mean/quantile max z      "
            f"{final_diag['stability']['max_mean_z']:.4f} / "
            f"{final_diag['stability']['max_quantile_z']:.4f}",
            f"IS exact returned draws               {len(post)}",
        ]
    else:
        inference_extra = [
            f"MCMC device                             {final_diag['device']}",
            f"MCMC chains x draws                     "
            f"{final_diag['n_chains']} x {final_diag['draws_per_chain']}",
            f"MCMC acceptance                         "
            f"{final_diag['acceptance_mean']:.3f}",
            f"MCMC max Rhat / min ESS                 "
            f"{final_diag['rhat_max']:.4f} / {final_diag['ess_min']:.1f}",
        ]
    extra = [
        OBSERVATION_CAVEAT,
        "Target: unweighted sum over events of mean within-event polygon CRPS.",
        f"Fixed beta (not tuned)                 {args.beta:g}",
        f"Design mixture local/prior             {args.local_fraction:.3f} / "
        f"{1 - args.local_fraction:.3f}",
        f"Refinement rounds                       {args.rounds}",
        f"Independent global truth r/aNRMSE       "
        f"{global_truth['pearson_r']:.4f} / "
        f"{global_truth['affine_nrmse']:.4f}",
        f"Independent local truth r/aNRMSE        "
        f"{local_truth['pearson_r']:.4f} / "
        f"{local_truth['affine_nrmse']:.4f}",
        f"Posterior-region truth r/Spearman       "
        f"{posterior_truth['pearson_r']:.4f} / "
        f"{posterior_truth['spearman_r']:.4f}",
        f"Posterior-region slope/intercept        "
        f"{posterior_truth['slope']:.4f} / "
        f"{posterior_truth['intercept']:.4f}",
        f"Posterior-region affine NRMSE           "
        f"{posterior_truth['affine_nrmse']:.4f}",
        *inference_extra,
        f"Full pre-release metadata               {meta_path.name}",
    ]
    metrics = finalize(
        args.name, post, setup, phase="11", n_pred=args.n_pred,
        param_names=setup.param_names,
        header=("Phase 11 observation-local semi-amortised plain-CRPS "
                "generalized posterior (Student-t simulator). All global, "
                "local, posterior-region, and "
                + ("importance-weight/replicate-stability"
                   if args.inference_engine == "importance" else "Rhat/ESS")
                + " gates passed before "
                "test-event evaluation."),
        extra_lines=extra)
    metadata["finalize_completed"] = True
    metadata["proper_test_metrics"] = metrics
    _json_write(meta_path, metadata)
    print(f"saved {checkpoint_path.name}, {meta_path.name}, and Phase-11 outputs")


if __name__ == "__main__":
    main()
