"""Phase 5 (b) -- Amortised Cost Estimation v2 (Gao, Deistler & Macke 2023).

This re-runs the project's GBI branch with the four improvements in
`npe_oddrin/ace.py`, each aimed at a documented weakness of the v1 result:

  1. per-event cost head        -> every weighting from ONE trained network
                                   (and it is what makes phase5_mmdpb possible)
  2. multi-bandwidth kernel     -> attacks the saturation that flattened the
                                   cost surface and made npe_mmd/npe_mmdw the
                                   most diffuse posteriors in the study
  3. J-draw U-statistic labels  -> lower label noise (J-2 extra sims per theta)
  4. beta by held-out CRPS      -> v1's coverage criterion picked a near-prior
                                   beta = 0.01 for the plain energy cost

The saved cost network (cache/<tag>.pt, e.g. cache/ace_mmd_J4.pt) is the input
to phase5_mmdpb.py, so run this first.

Usage:
    python scripts/phase5_ace.py --loss mmd --draws 4
    python scripts/phase5_ace.py --loss mmd --bw-scales 1.0     # v1's kernel,
                                 # i.e. the ablation that isolates improvement 2
    python scripts/phase5_ace.py --loss energy --draws 2
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _phase5 import (Setup, finalize, heldout_predictive_scores,
                     sbc_coverage)
from npe_oddrin import ace, gbi
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR

BETA_GRID = [0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0]


def cost_validation_record(mc, surrogate):
    """Scale and local-rank diagnostics, not just an easily inflated Pearson r."""
    mc = np.asarray(mc, dtype=float)
    surrogate = np.asarray(surrogate, dtype=float)
    if mc.shape != surrogate.shape or mc.ndim != 1 or len(mc) < 4:
        raise ValueError("cost validation needs matching 1-D arrays with >=4 rows")
    slope, intercept = np.polyfit(mc, surrogate, 1)
    resid = surrogate - mc
    affine_resid = surrogate - (intercept + slope * mc)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    affine_rmse = float(np.sqrt(np.mean(affine_resid ** 2)))
    scale = float(np.std(mc, ddof=1))
    rank_mc = pd.Series(mc).rank(method="average").to_numpy()
    rank_sur = pd.Series(surrogate).rank(method="average").to_numpy()
    q25 = float(np.quantile(mc, 0.25))
    low = mc <= q25
    low_scale = float(np.std(mc[low], ddof=1)) if low.sum() > 1 else float("nan")
    low_rmse = float(np.sqrt(np.mean(resid[low] ** 2)))
    return {
        "pearson_r": float(np.corrcoef(mc, surrogate)[0, 1]),
        "spearman_r": float(np.corrcoef(rank_mc, rank_sur)[0, 1]),
        "slope": float(slope), "intercept": float(intercept),
        "rmse": rmse, "nrmse": rmse / max(scale, 1e-12),
        "affine_rmse": affine_rmse,
        "affine_nrmse": affine_rmse / max(scale, 1e-12),
        "low_cost_q25": q25, "low_cost_n": int(low.sum()),
        "low_cost_pearson_r": float(np.corrcoef(mc[low], surrogate[low])[0, 1]),
        "low_cost_rmse": low_rmse,
        "low_cost_nrmse": low_rmse / max(low_scale, 1e-12),
    }


def mcmc_diagnostic_record(result, param_names, *, max_rhat=1.05,
                           min_ess=100.0, warn_ess=400.0):
    """JSON-safe ACE MCMC diagnostics plus hard/soft gate messages."""
    chains = result["chains"]
    rhat = torch.as_tensor(result["rhat"], dtype=torch.float64)
    effective = torch.as_tensor(result["ess"], dtype=torch.float64)
    acceptance = torch.as_tensor(result["acceptance_by_chain"],
                                 dtype=torch.float64)
    names = list(param_names[:rhat.numel()])
    names += [f"theta_{k}" for k in range(len(names), rhat.numel())]

    finite = {
        "chains": bool(torch.isfinite(chains).all()),
        "rhat": bool(torch.isfinite(rhat).all()),
        "ess": bool(torch.isfinite(effective).all()),
        "acceptance": bool(torch.isfinite(acceptance).all()),
        "final_step_size": bool(np.isfinite(result["final_step_size"])),
    }
    rhat_max = float(rhat.max()) if finite["rhat"] else float("nan")
    ess_min = float(effective.min()) if finite["ess"] else float("nan")
    worst_rhat = names[int(rhat.argmax())] if finite["rhat"] else None
    worst_ess = names[int(effective.argmin())] if finite["ess"] else None
    failures, warnings = [], []
    bad_finite = [key for key, ok in finite.items() if not ok]
    if bad_finite:
        failures.append("non-finite " + ", ".join(bad_finite))
    if finite["rhat"] and rhat_max > max_rhat:
        failures.append(
            f"max split-Rhat {rhat_max:.4f} for {worst_rhat} exceeds {max_rhat:.4f}")
    if finite["ess"] and ess_min < min_ess:
        failures.append(
            f"minimum ESS {ess_min:.1f} for {worst_ess} is below {min_ess:.1f}")
    elif finite["ess"] and ess_min < warn_ess:
        warnings.append(
            f"minimum ESS {ess_min:.1f} for {worst_ess} is below warning "
            f"threshold {warn_ess:.1f}")
    acceptance_mean = float(acceptance.mean()) if finite["acceptance"] else float("nan")
    if finite["acceptance"] and not 0.05 <= acceptance_mean <= 0.80:
        warnings.append(
            f"post-warmup acceptance {acceptance_mean:.3f} is outside [0.05, 0.80]")

    record = {
        "device": result["device"],
        "requested_draws": result["requested_draws"],
        "actual_draws": result["actual_draws"],
        "diagnostic_draws": result["diagnostic_draws"],
        "n_chains": result["n_chains"],
        "draws_per_chain": result["draws_per_chain"],
        "post_warmup_proposals_per_chain": result[
            "post_warmup_proposals_per_chain"],
        "burn": result["burn"], "thin": result["thin"],
        "n_iter": result["n_iter"],
        "initialization": result.get(
            "initialization", {"source": "prior", "pool_rows": result["n_chains"],
                               "selected_indices": None}),
        "final_step_size": result["final_step_size"],
        "acceptance_mean": acceptance_mean,
        "acceptance_min": (float(acceptance.min())
                           if finite["acceptance"] else float("nan")),
        "acceptance_max": (float(acceptance.max())
                           if finite["acceptance"] else float("nan")),
        "rhat_max": rhat_max,
        "rhat_median": (float(rhat.median())
                        if finite["rhat"] else float("nan")),
        "ess_min": ess_min,
        "ess_median": (float(effective.median())
                       if finite["ess"] else float("nan")),
        "worst_rhat_parameter": worst_rhat,
        "worst_ess_parameter": worst_ess,
        "parameter_names": names,
        "rhat_by_parameter": rhat.tolist(),
        "ess_by_parameter": effective.tolist(),
        "acceptance_by_chain": acceptance.tolist(),
        "finite": finite,
        "thresholds": {"max_rhat": max_rhat, "min_ess": min_ess,
                       "warn_ess": warn_ess},
        "gate_passed": not failures,
        "failures": failures,
        "warnings": warnings,
    }
    return record


def posterior_region_cost_validation(post, engine, ctx, s, *, kind, h2,
                                     tail_lambda, tail_threshold,
                                     total_lambda, weights, n_theta=32,
                                     n_mc=32, sim_batch=256,
                                     seed0=7_000_000):
    """Direct-score a cost-dispersed subset of posterior draws.

    Selection spans posterior surrogate-cost quantiles, rather than taking a
    contiguous MCMC slice.  Fresh simulations use one explicit seed per
    simulator batch; polygon and event-total coordinates come from the same
    call and hence are matched.  Scoring runs on the ACE engine device.
    """
    if n_theta < 4 or n_mc < 2:
        raise ValueError("posterior cost validation needs >=4 theta and >=2 MC draws")
    dev = engine.device
    weights_d = weights.to(dev) if weights is not None else None
    with torch.no_grad():
        surrogate_all = []
        for lo in range(0, len(post), 4096):
            surrogate_all.append(engine.net.total_cost(
                post[lo:lo + 4096].to(dev), ctx, weights_d).cpu())
        surrogate_all = torch.cat(surrogate_all)
    k = min(int(n_theta), len(post))
    order = torch.argsort(surrogate_all)
    positions = torch.linspace(0, len(order) - 1, k).round().long()
    selected_idx = order[positions]
    theta = post[selected_idx]
    surrogate = surrogate_all[selected_idx].double().numpy()

    xo = s.log_poly[s.train_poly].to(dev)
    total_o = s.log_total[s.train_ev].to(dev)
    ev_idx = s.ev_idx_tr.to(dev)
    h2_d = h2.to(dev) if h2 is not None else None
    direct, seeds = [], []
    # Bound simulator batch size while keeping each theta's J draws together.
    theta_batch = max(1, int(sim_batch) // int(n_mc))
    for lo in range(0, k, theta_batch):
        th = theta[lo:lo + theta_batch]
        seed = int(seed0 + lo)
        seeds.append(seed)
        out = s.sim.simulate(
            th.repeat_interleave(n_mc, dim=0), subset="All", seed=seed)
        b = len(th)
        poly = out["poly"][:, s.poly_is_train].reshape(
            b, n_mc, -1).to(dev)
        label_kw = {}
        if total_lambda:
            label_kw = {
                "total_draws": out["total"][:, s.train_ev_mask].reshape(
                    b, n_mc, -1).to(dev),
                "total_o": total_o[None, :].expand(b, -1),
                "total_lambda": total_lambda,
            }
        labels = ace.per_event_labels(
            poly, xo[None, :].expand(b, -1), ev_idx, s.n_ev,
            kind, h2_d, tail_lambda, tail_threshold, **label_kw)
        if weights_d is not None:
            labels = labels * weights_d[None, :]
        direct.append(labels.sum(dim=1).cpu())
    direct = torch.cat(direct).double().numpy()
    record = cost_validation_record(direct, surrogate)
    record.update({
        "n_theta": int(k), "mc_draws_per_theta": int(n_mc),
        "selection": "even posterior surrogate-cost quantiles",
        "selected_flat_indices": selected_idx.tolist(),
        "direct_cost": direct.tolist(),
        "surrogate_cost": surrogate.tolist(),
        "seed0": int(seed0), "simulator_batch_seeds": seeds,
        "simulator_device": str(s.sim.device),
        "scoring_device": str(dev),
    })
    return record


def assemble_draws(s, n_extra, batch, variant, include_totals=False):
    """(N, J, P_train) simulator draws: bank draw 1, the pair bank draw 2, and
    n_extra further draws if asked for."""
    # Variant-specific, theta-fingerprinted v2 caches.  The historical shared
    # pair/draw directories could silently combine a t/base simulator or a
    # stale same-length theta bank, destroying the unbiased same-theta label.
    from npe_oddrin.config import CACHE_DIR
    pair_dir = CACHE_DIR / f"simbank_pair_{variant}_v2"
    draw_dir = CACHE_DIR / f"simbank_draws_{variant}_v2"
    gbi.build_pair_bank(s.events, s.theta, batch=batch, sim=s.sim,
                        pair_dir=pair_dir)
    pair = gbi.load_pair_bank(s.n_bank, pair_dir=pair_dir,
                              bank_theta=s.theta)
    draws = [s.poly_tr, pair["poly2"][:, s.poly_is_train].contiguous()]
    totals = None
    if include_totals:
        totals = [s.total_tr,
                  pair["total2"][:, s.train_ev_mask].contiguous()]
    if n_extra > 0:
        ace.build_draw_bank(s.events, s.theta, n_extra, batch=batch, sim=s.sim,
                            draw_dir=draw_dir, require_total=include_totals)
        extra = ace.load_draw_bank(s.n_bank, draw_dir=draw_dir,
                                   bank_theta=s.theta,
                                   require_total=include_totals)
        extra_poly = extra["poly"] if include_totals else extra
        for d in range(extra_poly.shape[1]):
            draws.append(extra_poly[:, d][:, s.poly_is_train].contiguous())
            if include_totals:
                totals.append(
                    extra["total"][:, d][:, s.train_ev_mask].contiguous())
    poly_out = torch.stack(draws, dim=1)
    if not include_totals:
        return poly_out
    return poly_out, torch.stack(totals, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["mmd", "energy", "crps"], default="mmd")
    ap.add_argument("--tail-lambda", type=float, default=0.0,
                    help="for --loss crps: coefficient on proper twCRPS")
    ap.add_argument("--tail-threshold", type=float, default=100.0,
                    help="death-count threshold for twCRPS")
    ap.add_argument("--total-lambda", type=float, default=0.0,
                    help="for --loss crps: coefficient on event-total CRPS; "
                         "tail-lambda then also adds event-total twCRPS")
    ap.add_argument("--draws", type=int, default=2,
                    help="total simulator draws J per theta (>=2)")
    ap.add_argument("--bw-scales", type=float, nargs="+", default=list(ace.BW_SCALES),
                    help="bandwidth ladder; pass a single 1.0 to reproduce v1")
    ap.add_argument("--variant", choices=["base", "t"], default="base")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--sim-batch", type=int, default=256)
    ap.add_argument("--sim-device", default="auto",
                    help="simulator device (default auto: CUDA when available)")
    ap.add_argument("--beta-by", choices=["crps", "compound", "coverage"],
                    default="crps")
    ap.add_argument("--betas", type=float, nargs="+", default=BETA_GRID)
    ap.add_argument("--fixed-beta", type=float, default=None,
                    help="use this beta directly and skip SBC/held-out beta "
                         "calibration (for a convergence retry)")
    ap.add_argument("--n-cal", type=int, default=25)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--mcmc-device", default=None,
                    help="ACE posterior device (default CUDA > MPS > CPU, or "
                         "ODDRIN_TRAIN_DEVICE)")
    ap.add_argument("--mcmc-chains", type=int, default=400)
    ap.add_argument("--mcmc-burn", type=int, default=3000)
    ap.add_argument("--mcmc-thin", type=int, default=5)
    ap.add_argument("--mcmc-max-rhat", type=float, default=1.05)
    ap.add_argument("--mcmc-min-ess", type=float, default=100.0,
                    help="hard minimum per-parameter ESS for finalization")
    ap.add_argument("--mcmc-warn-ess", type=float, default=400.0,
                    help="warn below this per-parameter ESS")
    ap.add_argument("--mcmc-init-model", default=None,
                    help="saved NPE checkpoint name (without .pt) whose real-"
                         "observation posterior initializes final ACE chains")
    ap.add_argument("--cost-min-r", type=float, default=0.95,
                    help="abort before MCMC if cost validation Pearson r is lower")
    ap.add_argument("--cost-max-nrmse", type=float, default=0.25,
                    help="abort before MCMC if affine-calibrated cost RMSE / "
                         "MC-cost sd is higher; slope is absorbed by beta and "
                         "a constant intercept cancels from the posterior")
    ap.add_argument("--posterior-cost-n-theta", type=int, default=32,
                    help="posterior draws spanning surrogate-cost quantiles")
    ap.add_argument("--posterior-cost-mc-draws", type=int, default=32,
                    help="fresh matched simulator draws per posterior theta")
    ap.add_argument("--posterior-cost-min-r", type=float, default=0.90,
                    help="post-MCMC direct-cost Pearson gate")
    ap.add_argument("--posterior-cost-max-nrmse", type=float, default=0.35,
                    help="post-MCMC affine NRMSE gate")
    ap.add_argument("--weightings", nargs="+", default=["plain", "weighted"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--reuse-cost", default=None,
                    help="load cache/<name>.pt instead of retraining the ACE "
                         "cost net; arguments must match its metadata")
    args = ap.parse_args()
    if args.draws < 2:
        raise SystemExit("--draws must be at least 2")
    if args.tail_lambda < 0 or args.total_lambda < 0:
        raise SystemExit("--tail-lambda and --total-lambda must be non-negative")
    if args.loss != "crps" and (args.tail_lambda or args.total_lambda):
        raise SystemExit("--tail-lambda/--total-lambda are only valid with --loss crps")
    if args.fixed_beta is not None and args.fixed_beta <= 0:
        raise SystemExit("--fixed-beta must be positive")
    os.environ["ODDRIN_SIM_DEVICE"] = args.sim_device
    tag = args.tag or (f"ace_{args.loss}"
                       + (f"_tw{args.tail_lambda:g}" if
                          args.loss == "crps" and args.tail_lambda else "")
                       + (f"_tot{args.total_lambda:g}" if
                          args.loss == "crps" and args.total_lambda else "")
                       + ("" if len(args.bw_scales) > 1 else "_bw1")
                       + (f"_J{args.draws}" if args.draws != 2 else ""))

    s = Setup(variant=args.variant, max_sims=args.max_sims)
    print(f"bank: {s.n_bank} sims, {s.n_ev} train events", flush=True)

    include_totals = args.loss == "crps" and args.total_lambda > 0
    assembled = assemble_draws(
        s, max(args.draws - 2, 0), args.sim_batch, args.variant,
        include_totals=include_totals)
    if include_totals:
        draws, total_draws = assembled
    else:
        draws, total_draws = assembled, None
    J = draws.shape[1]
    n_sims = s.n_bank * J
    print(f"labels from J={J} draws per theta ({n_sims} simulations total)",
          flush=True)

    # An explicit --tag is allowed for reproducible reruns, but never let it
    # silently overwrite a checkpoint representing a different score.
    tag_path = CACHE_DIR / f"{tag}.pt"
    if not args.reuse_cost and tag_path.exists():
        old_meta = torch.load(tag_path, map_location="cpu",
                              weights_only=False).get("meta", {})
        tag_expected = {
            "loss": args.loss, "J": J, "variant": args.variant,
            "bw_scales": [float(v) for v in args.bw_scales],
        }
        if args.loss == "crps":
            tag_expected.update(
                tail_lambda=args.tail_lambda,
                tail_threshold=args.tail_threshold,
                total_lambda=args.total_lambda)
        tag_mismatch = {}
        for key, wanted in tag_expected.items():
            got = old_meta.get(key, 0.0 if key == "total_lambda" else None)
            if key == "bw_scales" and got is not None:
                got = [float(v) for v in got]
            if got != wanted:
                tag_mismatch[key] = (got, wanted)
        if tag_mismatch:
            raise SystemExit(
                f"refusing to overwrite cache/{tag}.pt with a different ACE "
                f"target: {tag_mismatch}; choose a fresh --tag")

    h2 = None
    if args.loss == "mmd":
        base = ace.median_bandwidths(s.poly_tr, s.ev_idx_tr, s.n_ev,
                                     scales=(1.0,))
        h = base * torch.tensor(args.bw_scales, dtype=base.dtype)[None, :]
        h2 = h ** 2
        print(f"median-heuristic bandwidth: mean {base.mean():.3f} "
              f"(min {base.min():.3f}, max {base.max():.3f}); "
              f"ladder x{args.bw_scales}", flush=True)

    if args.reuse_cost:
        net, meta = ace.load_cost_net(s.events, args.reuse_cost)
        expected = {"loss": args.loss, "J": J, "variant": args.variant}
        if args.loss == "crps":
            expected.update(tail_lambda=args.tail_lambda,
                            tail_threshold=args.tail_threshold)
            # Pre-joint checkpoints did not record the zero default.  Treat a
            # missing field as zero for exact backward compatibility, while a
            # nonzero request must match explicitly.
            got_total_lambda = float(meta.get("total_lambda", 0.0))
            if got_total_lambda != args.total_lambda:
                raise SystemExit(
                    "reused cost net metadata mismatch: "
                    f"{{'total_lambda': ({got_total_lambda}, {args.total_lambda})}}")
        mismatch = {k: (meta.get(k), v) for k, v in expected.items()
                    if meta.get(k) != v}
        got_bw = [float(v) for v in meta.get("bw_scales", [])]
        want_bw = [float(v) for v in args.bw_scales]
        if got_bw != want_bw:
            mismatch["bw_scales"] = (got_bw, want_bw)
        if mismatch:
            raise SystemExit(f"reused cost net metadata mismatch: {mismatch}")
        hist = {"best_val": float(meta["best_val"]), "train": [], "val": []}
        print(f"loaded cost net cache/{args.reuse_cost}.pt "
              f"(best val {hist['best_val']:.5f})", flush=True)
    else:
        # Seed before construction so repeated ACE runs control neural weights.
        torch.manual_seed(0)
        net = ace.PerEventCostNet(s.events, subset="Train", dim=s.dim,
                                  transform=s.transform)
        t0 = time.time()
        hist = ace.train_cost_net(net, s.theta, draws, s.poly_tr, s.total_tr,
                                  s.ev_idx_tr, s.n_ev, kind=args.loss, h2=h2,
                                  max_epochs=args.epochs, patience=args.patience,
                                  tail_lambda=args.tail_lambda,
                                  tail_threshold_count=args.tail_threshold,
                                  total_draws_tr=total_draws,
                                  total_lambda=args.total_lambda)
        print(f"cost net trained in {(time.time()-t0)/60:.1f} min, "
              f"best val {hist['best_val']:.5f}", flush=True)
        ace.save_cost_net(net, tag, meta={
            "loss": args.loss, "bw_scales": args.bw_scales, "J": J,
            "n_bank": s.n_bank, "n_sims": n_sims, "variant": args.variant,
            "tail_lambda": args.tail_lambda,
            "tail_threshold": args.tail_threshold,
            "total_lambda": args.total_lambda,
            "draw_cache_schema": (ace.DRAW_CACHE_SCHEMA
                                  if include_totals else None),
            "best_val": hist["best_val"]})

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("standardised MSE"); ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase5_{tag}_costloss.png", dpi=130)
        plt.close(fig)

    # Keep the validation below on CPU; the engine then moves the cost network
    # back to CUDA (when available/requested) for all MCMC target evaluations.
    ctx_o_cpu = net.context(s.poly_x_o, s.event_x_o)

    # --- validate the surrogate against a Monte-Carlo score -----------------
    torch.manual_seed(5)
    val_theta = s.prior.sample(max(args.n_cal * 2, 12))[:, :s.dim]
    xo_tr = s.log_poly[s.train_poly]
    total_o_tr = s.log_total[s.train_ev]
    mc, sur = [], []
    for i_val, th in enumerate(val_theta):
        d = s.sim.simulate(th[None, :].expand(2 * J * 4, -1), subset="All",
                           seed=5_000_000 + i_val)
        pv = d["poly"][:, s.poly_is_train]
        tv = d["total"][:, s.train_ev_mask] if include_totals else None
        chunks = []
        for i in range(pv.shape[0] // J):
            joint = ({"total_draws": tv[i * J:(i + 1) * J][None, ...],
                      "total_o": total_o_tr[None, :],
                      "total_lambda": args.total_lambda}
                     if include_totals else {})
            chunks.append(ace.per_event_labels(
                pv[i * J:(i + 1) * J][None, ...], xo_tr[None, :],
                s.ev_idx_tr, s.n_ev, args.loss, h2, args.tail_lambda,
                args.tail_threshold, **joint))
        mc.append(float(torch.cat(chunks).mean(0).sum()))
        with torch.no_grad():
            sur.append(float(net.total_cost(th[None, :], ctx_o_cpu)[0]))
    mc, sur = np.array(mc), np.array(sur)
    cost_diag = cost_validation_record(mc, sur)
    r_val = cost_diag["pearson_r"]
    print("cost-net validation: "
          f"Pearson r={r_val:.4f}, Spearman r={cost_diag['spearman_r']:.4f}, "
          f"slope={cost_diag['slope']:.4f}, intercept={cost_diag['intercept']:.4f}, "
          f"raw/affine NRMSE={cost_diag['nrmse']:.4f}/"
          f"{cost_diag['affine_nrmse']:.4f}; low-cost r="
          f"{cost_diag['low_cost_pearson_r']:.4f}, low-cost NRMSE="
          f"{cost_diag['low_cost_nrmse']:.4f}", flush=True)
    if (not all(np.isfinite(v) for k, v in cost_diag.items()
                if k not in ("low_cost_q25", "low_cost_n"))
            or r_val < args.cost_min_r
            or cost_diag["affine_nrmse"] > args.cost_max_nrmse):
        raise RuntimeError(
            "cost-net validation gate failed before generalized-posterior MCMC: "
            f"{cost_diag}; required r>={args.cost_min_r} and "
            f"affine NRMSE<={args.cost_max_nrmse}")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(mc, sur, s=14, alpha=0.6)
    lim = [min(mc.min(), sur.min()), max(mc.max(), sur.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel(f"Monte-Carlo {args.loss} cost")
    ax.set_ylabel("amortised c_psi (summed over events)")
    ax.set_title(f"{tag}: cost validation, r={r_val:.3f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_{tag}_costcheck.png", dpi=140)
    plt.close(fig)

    engine = ace.GBIPosterior(net, s.transform, prior=s.prior,
                              device=args.mcmc_device)
    ctx_o = engine.context(s.poly_x_o, s.event_x_o)
    print(f"ACE MCMC device: {engine.device}", flush=True)

    # --- beta selection + posterior, per weighting --------------------------
    all_rows = []
    for weighting in args.weightings:
        w = None
        if weighting == "weighted":
            w = gbi.event_weights(s.poly_x_o, s.ev_idx_tr, s.n_ev,
                                  "weighted")[0]

        def sample_fn(p, t, n):
            c = engine.context(p, t)
            # Weighting is part of the observation-dependent generalized
            # posterior.  SBC/held-out calls pass a fresh simulated context,
            # so reusing weights from the real observation would calibrate a
            # different target.  Compute weights from this context instead.
            w_ctx = None
            if weighting == "weighted":
                w_ctx = gbi.event_weights(p, s.ev_idx_tr, s.n_ev,
                                          "weighted")[0]
            return engine.sample(c, sample_fn.beta, weights=w_ctx,
                                 n_chains=max(n // 20, 40), n_samples=n,
                                 burn=1200, thin=5, seed=0)

        rows = []
        if args.fixed_beta is not None:
            beta_star = float(args.fixed_beta)
            beta_source = "fixed/reused (--fixed-beta); calibration skipped"
            rows.append({
                "weighting": weighting, "beta": beta_star,
                "cov50": float("nan"), "cov90": float("nan"),
                "cov95": float("nan"), "ho_crps": float("nan"),
                "ho_twcrps100": float("nan"), "ho_compound": float("nan"),
                "beta_source": "fixed",
            })
            print(f"  [{weighting}] fixed beta = {beta_star}; skipping "
                  "SBC/held-out calibration", flush=True)
        else:
            for beta in args.betas:
                sample_fn.beta = beta
                c50, c90, c95 = sbc_coverage(
                    sample_fn, s, n_obs=args.n_cal, n_draw=400)
                hs = heldout_predictive_scores(
                    sample_fn, s, n_obs=max(args.n_cal // 2, 2), n_draw=200)
                ho, ho_tw = hs["crps"], hs["twcrps100"]
                rows.append({
                    "weighting": weighting, "beta": beta, "cov50": c50,
                    "cov90": c90, "cov95": c95, "ho_crps": ho,
                    "ho_twcrps100": ho_tw,
                    "ho_compound": ho + args.tail_lambda * ho_tw,
                    "beta_source": args.beta_by,
                })
                print(f"  [{weighting}] beta {beta:<7.4g} cov50 {c50:.3f} "
                      f"cov90 {c90:.3f} cov95 {c95:.3f}  ho-CRPS {ho:.4f} "
                      f"ho-twCRPS100 {ho_tw:.4f}", flush=True)
            if args.beta_by == "crps":
                best = min(rows, key=lambda r: r["ho_crps"])
            elif args.beta_by == "compound":
                best = min(rows, key=lambda r: r["ho_compound"])
            else:
                best = min(rows, key=lambda r: abs(r["cov90"] - 0.90))
            beta_star = best["beta"]
            beta_source = f"calibrated by {args.beta_by}"
            print(f"  [{weighting}] chosen beta = {beta_star} "
                  f"(by {args.beta_by})", flush=True)

        name = f"npe_{tag}" + ("w" if weighting == "weighted" else "")
        if args.post_samples < 8:
            raise SystemExit("--post-samples must be at least 8 for split-Rhat")
        # At least four retained draws per chain are required by split-Rhat.
        # Reduce the requested chain count for unusually small smoke-test runs.
        n_chains = min(args.mcmc_chains, args.post_samples // 4)
        initial_theta = None
        init_model_record = {"checkpoint": None, "pool_rows": 0}
        if args.mcmc_init_model:
            from npe_oddrin.npe import load_model
            init_path = CACHE_DIR / f"{args.mcmc_init_model}.pt"
            if not init_path.exists():
                raise FileNotFoundError(f"MCMC initializer not found: {init_path}")
            init_ckpt = torch.load(init_path, map_location="cpu",
                                   weights_only=True)
            init_dim = int(init_ckpt["hparams"]["dim"])
            init_variant = init_ckpt.get("meta", {}).get("variant")
            if init_dim != s.dim:
                raise ValueError(
                    f"MCMC initializer {args.mcmc_init_model} has dim {init_dim}, "
                    f"expected {s.dim}")
            if init_variant is not None and init_variant != args.variant:
                raise ValueError(
                    f"MCMC initializer variant {init_variant!r} does not match "
                    f"ACE variant {args.variant!r}")
            init_model = load_model(s.events, args.mcmc_init_model).to(
                engine.device).eval()
            pool_rows = max(4 * n_chains, n_chains)
            torch.manual_seed(12_345)
            with torch.no_grad():
                initial_theta = init_model.sample(
                    pool_rows, s.poly_x_o.to(engine.device),
                    s.event_x_o.to(engine.device)).cpu()
            del init_model
            if engine.device.type == "cuda":
                torch.cuda.empty_cache()
            init_model_record = {
                "checkpoint": args.mcmc_init_model,
                "checkpoint_path": str(init_path),
                "checkpoint_variant": init_variant,
                "pool_rows": int(pool_rows), "sample_seed": 12_345,
            }
            print(f"  initialized {n_chains} ACE chains from a "
                  f"{pool_rows}-draw {args.mcmc_init_model} NPE pool", flush=True)
        mcmc = engine.sample(
            ctx_o, beta_star, weights=w, n_chains=n_chains,
            n_samples=args.post_samples, burn=args.mcmc_burn,
            thin=args.mcmc_thin, seed=123, return_diagnostics=True,
            initial_theta=initial_theta)
        post = mcmc["samples"]
        diag = mcmc_diagnostic_record(
            mcmc, s.param_names, max_rhat=args.mcmc_max_rhat,
            min_ess=args.mcmc_min_ess, warn_ess=args.mcmc_warn_ess)
        diag["cost_validation"] = cost_diag
        diag["cost_validation_gate"] = {
            "min_pearson_r": args.cost_min_r,
            "max_nrmse": args.cost_max_nrmse,
            "passed": True,
        }
        diag["score_configuration"] = {
            "loss": args.loss, "tail_lambda": args.tail_lambda,
            "tail_threshold": args.tail_threshold,
            "total_lambda": args.total_lambda, "weighting": weighting,
        }
        diag["beta_selection"] = {
            "beta": beta_star, "source": beta_source,
            "calibration_skipped": args.fixed_beta is not None,
        }
        diag["initialization_model"] = init_model_record
        diag_path = OUTPUT_DIR / f"phase5_{name}_mcmc_meta.json"
        print(f"  MCMC {diag['n_chains']} chains x {diag['draws_per_chain']} "
              f"draws on {diag['device']}; acceptance {diag['acceptance_mean']:.3f}; "
              f"R-hat max {diag['rhat_max']:.4f}; ESS min {diag['ess_min']:.1f}",
              flush=True)
        for warning in diag["warnings"]:
            print(f"  WARNING: {warning}", flush=True)
        if diag["failures"]:
            diag_path.write_text(json.dumps(diag, indent=2, allow_nan=True))
            raise RuntimeError(
                f"{name}: ACE MCMC convergence gate failed; refusing to finalize: "
                + "; ".join(diag["failures"])
                + f". Full diagnostics: {diag_path}")

        post_cost_diag = posterior_region_cost_validation(
            post, engine, ctx_o, s, kind=args.loss, h2=h2,
            tail_lambda=args.tail_lambda, tail_threshold=args.tail_threshold,
            total_lambda=args.total_lambda, weights=w,
            n_theta=args.posterior_cost_n_theta,
            n_mc=args.posterior_cost_mc_draws, sim_batch=args.sim_batch)
        post_cost_finite = all(np.isfinite(post_cost_diag[key]) for key in (
            "pearson_r", "spearman_r", "slope", "intercept",
            "affine_nrmse"))
        post_cost_passed = (
            post_cost_finite
            and post_cost_diag["pearson_r"] >= args.posterior_cost_min_r
            and post_cost_diag["affine_nrmse"]
            <= args.posterior_cost_max_nrmse)
        diag["posterior_region_cost_validation"] = post_cost_diag
        diag["posterior_region_cost_gate"] = {
            "min_pearson_r": args.posterior_cost_min_r,
            "max_affine_nrmse": args.posterior_cost_max_nrmse,
            "passed": bool(post_cost_passed),
        }
        diag_path.write_text(json.dumps(diag, indent=2, allow_nan=True))
        print(
            "  posterior-region direct cost: "
            f"Pearson r={post_cost_diag['pearson_r']:.4f}, "
            f"Spearman r={post_cost_diag['spearman_r']:.4f}, "
            f"slope={post_cost_diag['slope']:.4f}, "
            f"intercept={post_cost_diag['intercept']:.4f}, "
            f"affine NRMSE={post_cost_diag['affine_nrmse']:.4f} "
            f"({post_cost_diag['n_theta']} theta x "
            f"{post_cost_diag['mc_draws_per_theta']} fresh draws; "
            f"sim {post_cost_diag['simulator_device']}, score "
            f"{post_cost_diag['scoring_device']})",
            flush=True)
        if not post_cost_passed:
            raise RuntimeError(
                f"{name}: posterior-region surrogate exploitation gate failed; "
                f"direct-cost Pearson r={post_cost_diag['pearson_r']:.4f} "
                f"(need >= {args.posterior_cost_min_r:.4f}), affine NRMSE="
                f"{post_cost_diag['affine_nrmse']:.4f} "
                f"(need <= {args.posterior_cost_max_nrmse:.4f}). "
                f"Refusing to finalize. Full diagnostics: {diag_path}")

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(post_cost_diag["direct_cost"],
                   post_cost_diag["surrogate_cost"], s=22, alpha=0.7)
        ax.set_xlabel(f"fresh-simulator {args.loss} cost")
        ax.set_ylabel("amortised cost")
        ax.set_title(f"{name}: posterior region, "
                     f"r={post_cost_diag['pearson_r']:.3f}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase5_{name}_postcostcheck.png", dpi=140)
        plt.close(fig)
        m = finalize(
            name, post, s,
            header=(f"ACE v2 generalized posterior. loss={args.loss}, "
                    f"bandwidth scales={args.bw_scales}, J={J} draws "
                    f"({n_sims} sims), weighting={weighting}, "
                    f"tail_lambda={args.tail_lambda}, "
                    f"tail_threshold={args.tail_threshold}, "
                    f"total_lambda={args.total_lambda}, "
                    f"beta*={beta_star} ({beta_source})."),
            extra_lines=[
                f"cost-net best val MSE (standardised) {hist['best_val']:.5f}",
                f"cost-net vs Monte-Carlo Pearson r    {r_val:.4f}",
                f"cost-net Spearman / slope / intercept {cost_diag['spearman_r']:.4f} / "
                f"{cost_diag['slope']:.4f} / {cost_diag['intercept']:.4f}",
                f"cost-net RMSE / NRMSE                {cost_diag['rmse']:.4f} / "
                f"{cost_diag['nrmse']:.4f}",
                f"cost-net affine RMSE / NRMSE         "
                f"{cost_diag['affine_rmse']:.4f} / "
                f"{cost_diag['affine_nrmse']:.4f}",
                f"cost-net low-cost r / NRMSE          "
                f"{cost_diag['low_cost_pearson_r']:.4f} / "
                f"{cost_diag['low_cost_nrmse']:.4f}",
                f"posterior direct-cost r / Spearman  "
                f"{post_cost_diag['pearson_r']:.4f} / "
                f"{post_cost_diag['spearman_r']:.4f}",
                f"posterior direct slope / intercept  "
                f"{post_cost_diag['slope']:.4f} / "
                f"{post_cost_diag['intercept']:.4f}",
                f"posterior direct affine NRMSE       "
                f"{post_cost_diag['affine_nrmse']:.4f}",
                f"posterior direct MC design          "
                f"{post_cost_diag['n_theta']} theta x "
                f"{post_cost_diag['mc_draws_per_theta']} draws on "
                f"{post_cost_diag['simulator_device']}",
                f"MCMC device                          {diag['device']}",
                f"MCMC returned / diagnostic draws     {diag['actual_draws']} / "
                f"{diag['diagnostic_draws']}",
                f"MCMC chains x draws                  {diag['n_chains']} x "
                f"{diag['draws_per_chain']}",
                f"MCMC post-warmup acceptance          {diag['acceptance_mean']:.3f} "
                f"[{diag['acceptance_min']:.3f}, {diag['acceptance_max']:.3f}]",
                f"MCMC split-Rhat max / median         {diag['rhat_max']:.4f} / "
                f"{diag['rhat_median']:.4f}",
                f"MCMC ESS min / median                {diag['ess_min']:.1f} / "
                f"{diag['ess_median']:.1f}",
                f"MCMC diagnostic metadata             {diag_path.name}",
                f"MCMC initialization                  "
                f"{diag['initialization']['source']}"
                + (f" via {args.mcmc_init_model}"
                   if args.mcmc_init_model else ""),
                f"beta provenance                      {beta_source}",
                *[f"MCMC WARNING: {warning}" for warning in diag["warnings"]],
                f"beta selection table:",
                "  beta       cov50  cov90  cov95  ho_CRPS  ho_twCRPS100",
                *[f"  {r['beta']:<9.4g}  {r['cov50']:.3f}  {r['cov90']:.3f}  "
                  f"{r['cov95']:.3f}  {r['ho_crps']:.4f}  "
                  f"{r['ho_twcrps100']:.4f}" for r in rows],
            ],
            n_pred=args.n_pred, param_names=s.param_names)
        diag_row = {"mcmc_device": diag["device"],
                    "mcmc_actual_draws": diag["actual_draws"],
                    "mcmc_diagnostic_draws": diag["diagnostic_draws"],
                    "mcmc_acceptance": diag["acceptance_mean"],
                    "mcmc_rhat_max": diag["rhat_max"],
                    "mcmc_ess_min": diag["ess_min"],
                    "mcmc_gate_passed": diag["gate_passed"],
                    "posterior_cost_r": post_cost_diag["pearson_r"],
                    "posterior_cost_spearman": post_cost_diag["spearman_r"],
                    "posterior_cost_affine_nrmse":
                        post_cost_diag["affine_nrmse"],
                    "posterior_cost_gate_passed": post_cost_passed}
        all_rows += [
            {**r, "name": name,
             **({} if r["beta"] != beta_star else {**m, **diag_row})}
            for r in rows]

    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_DIR / f"phase5_{tag}_betasweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for weighting in args.weightings:
        d = df[df.weighting == weighting].drop_duplicates("beta")
        axes[0].plot(d.beta, d.ho_crps, "o-", label=weighting)
        axes[1].plot(d.beta, d.cov90, "o-", label=weighting)
    axes[1].axhline(0.90, ls=":", color="grey")
    for ax, lab in zip(axes, ["held-out predictive poly-CRPS",
                              "SBC 90% coverage"]):
        ax.set_xscale("log"); ax.set_xlabel("beta"); ax.set_ylabel(lab)
        ax.legend(fontsize=8)
    fig.suptitle(f"{tag}: temperature selection")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_{tag}_betasweep.png", dpi=140)
    plt.close(fig)
    print(f"\nsaved cost net cache/{tag}.pt and phase5_{tag}_* outputs")


if __name__ == "__main__":
    main()
