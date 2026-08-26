"""Phase 2 -- scoring-rule-trained flow (amortised variational Generalized
Bayes). The "best-of-both" candidate: a conditional flow q(theta|x) trained by
reverse-KL VI against pi(theta) exp(-beta c_psi(theta,x)), with c_psi the
trained bounded RBF-MMD (size-weighted) cost. Sharp density + robust/weighted
target + O(1) amortised inference.

Sweeps beta and selects by HELD-OUT PREDICTIVE CRPS on simulated observations
(the metric we ultimately report) rather than coverage alone -- the point is to
test whether the flow's sharpness plus a CRPS-chosen beta escapes the
diffuse/high-CRPS regime of the MCMC'd GBI posteriors.

Usage: .venv/bin/python legacy/phase2_srflow.py
"""
import argparse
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

from _common import crps_ensemble, metrics_block, pred_plot
from npe_oddrin import gbi, simbank, srflow
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, PARAM_NAMES, UNIFORM_BOUNDS
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model
from npe_oddrin.priors import Prior
from npe_oddrin.simulator import MortalitySimulator

BETA_GRID = [0.1, 0.5, 2.0]
NAME = "npe_srflow"


def make_flow(events):
    return NPEModel(events, subset="Train", use_poly=True, dim=12,
                    transform=ParamTransform(12, UNIFORM_BOUNDS))


def heldout_crps(flow, sim, poly_is_train, ev_mask, n_obs=20, n_draw=200, seed=1):
    """Mean per-polygon predictive CRPS on fresh simulated observations."""
    torch.manual_seed(seed)
    th = Prior().sample(n_obs)
    out = sim.simulate(th, subset="All")
    poly_tr = out["poly"][:, poly_is_train]
    total_tr = out["total"][:, ev_mask]
    vals = []
    for k in range(n_obs):
        post = flow.sample(n_draw, poly_tr[k:k + 1], total_tr[k:k + 1])
        pred = sim.simulate(post, subset="All")
        c = crps_ensemble(poly_tr[k].numpy(), pred["poly"][:, poly_is_train].numpy())
        vals.append(c.mean())
    return float(np.mean(vals))


def sbc_coverage(flow, sim, poly_is_train, ev_mask, n_obs=80, n_draw=400, seed=2):
    torch.manual_seed(seed)
    th = Prior().sample(n_obs)
    out = sim.simulate(th, subset="All")
    poly_tr = out["poly"][:, poly_is_train]
    total_tr = out["total"][:, ev_mask]
    c50 = c90 = 0.0
    for k in range(n_obs):
        post = flow.sample(n_draw, poly_tr[k:k + 1], total_tr[k:k + 1])
        q = (post < th[k][None, :]).float().mean(0)
        c50 += ((q >= 0.25) & (q <= 0.75)).float().mean().item()
        c90 += ((q >= 0.05) & (q <= 0.95)).float().mean().item()
    return c50 / n_obs, c90 / n_obs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    events = load_events_cached()
    sim = MortalitySimulator(events)

    bank = simbank.load()
    n_bank = bank["theta"].shape[0]
    gbi.build_pair_bank(events, bank["theta"])
    pair = gbi.load_pair_bank(n_bank)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_event_all = sim.poly_event_index("All")
    poly_is_train, ev_idx_tr = gbi.renumber_events(poly_event_all, train_ev_mask)
    n_ev = int(train_ev_mask.sum())
    poly1_tr = bank["poly"][:, poly_is_train].contiguous()
    poly2_tr = pair["poly2"][:, poly_is_train].contiguous()
    total1_tr = bank["total"][:, train_ev_mask].contiguous()

    # --- amortised cost network: bounded RBF-MMD, size-weighted (best bias) ---
    bandwidth = gbi.median_bandwidth(poly1_tr, ev_idx_tr, n_ev)
    cost_net = gbi.CostNetwork(events, subset="Train", dim=12,
                               transform=ParamTransform(12, UNIFORM_BOUNDS))
    print("training cost net (mmd, weighted)...", flush=True)
    gbi.train_cost_net(cost_net, bank["theta"], poly1_tr, poly2_tr, total1_tr,
                       ev_idx_tr, n_ev, "weighted", kind="mmd",
                       bandwidth=bandwidth)

    # --- sweep beta, select by held-out predictive CRPS -----------------------
    sweep = []
    best = None
    for beta in BETA_GRID:
        flow = make_flow(events)
        t0 = time.time()
        hist = srflow.train_vigbi(flow, cost_net, poly1_tr, total1_tr, beta,
                                  max_epochs=80, patience=10)
        ho = heldout_crps(flow, sim, poly_is_train, train_ev_mask)
        c50, c90 = sbc_coverage(flow, sim, poly_is_train, train_ev_mask)
        sweep.append((beta, ho, c50, c90, hist["best_val"]))
        print(f"beta {beta}: heldout poly-CRPS {ho:.4f}  cov50 {c50:.3f} "
              f"cov90 {c90:.3f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
        if best is None or ho < best[1]:
            best = (beta, ho, flow)

    beta_star, _, flow = best
    print(f"chosen beta = {beta_star} (min held-out CRPS)", flush=True)
    save_model(flow, NAME, meta={"n_sims": 2 * n_bank, "beta": beta_star,
                                 "cost": "mmd-weighted"})

    fig, ax = plt.subplots(figsize=(6, 4))
    b = [s[0] for s in sweep]
    ax.plot(b, [s[1] for s in sweep], "o-", color="tab:red")
    ax.set_xscale("log"); ax.set_xlabel("beta")
    ax.set_ylabel("held-out predictive poly-CRPS")
    ax.axvline(beta_star, ls="--", color="k")
    ax.set_title("VI-GBI flow: beta selection by predictive CRPS")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{NAME}_betasweep.png", dpi=130)
    plt.close(fig)

    # --- real data: instant amortised posterior ------------------------------
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = flow.sample(4000, log_poly[train_poly][None, :],
                       log_total[train_ev][None, :])

    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for k in range(12):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    fig.suptitle(f"{NAME}: amortised VI-GBI posterior (beta={beta_star}, "
                 f"mmd-weighted cost)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{NAME}_posteriors.png", dpi=140)
    plt.close(fig)

    torch.manual_seed(11)
    pred = sim.simulate(post[:1000], subset="All")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pred["total"].numpy(),
              train_ev.numpy(), f"{NAME} -- TOTAL")
    pred_plot(axes[1], log_poly.numpy(), pred["poly"].numpy(),
              train_poly.numpy(), f"{NAME} -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{NAME}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{NAME}_metrics.txt", "w") as fh:
        fh.write(f"VI-GBI flow (amortised generalized Bayes via NPE); cost = "
                 f"mmd-weighted; bank {n_bank} x2 draws ({2*n_bank} sims)\n")
        fh.write(f"beta*={beta_star} chosen by held-out predictive poly-CRPS\n\n")
        fh.write("beta sweep (held-out CRPS / SBC coverage):\n")
        fh.write("  beta   ho_CRPS  cov50  cov90\n")
        for bt, ho, c50, c90, _ in sweep:
            fh.write(f"  {bt:<5.3g}  {ho:.4f}  {c50:.3f}  {c90:.3f}\n")
        fh.write("\nposterior means:\n")
        for k, pn in enumerate(PARAM_NAMES):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} "
                     f"(sd {post[:, k].std():.3f})\n")
        fh.write("\n== own-model predictive (base Gaussian simulator) ==\n")
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{NAME}_posterior.parquet")
    pd.DataFrame({"tensor": pred["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{NAME}_predictive_poly.parquet")
    print("done:", NAME, flush=True)


if __name__ == "__main__":
    main()
