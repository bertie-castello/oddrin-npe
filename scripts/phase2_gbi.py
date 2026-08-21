"""Phase 2 fix (iv) -- Generalized Bayesian Inference via amortised cost
estimation (Gao et al. 2023). The only branch of the CLAUDE.md plan not yet
tried; the GBI/scoring-rule counterpart of the thesis's energy-score ABC-SMC.

Pipeline:
  1. build a second simulator draw per bank theta (cache/simbank_pair);
  2. train c_psi(theta, x_o) to regress the per-event energy-score cost, with
     targets x_o drawn from the prior predictive (amortised over observations);
  3. calibrate the temperature beta for ~nominal coverage on simulated obs;
  4. sample the generalized posterior pi(theta) exp(-beta c_psi) at the real
     train-event observation by adaptive RWM;
  5. validate c_psi against a Monte-Carlo energy score (sanity check);
  6. save posterior / predictive / metrics for phase 3.

Two cost variants:
  --variant plain    : sum_e ES_e   (the ABC-SMC-equivalent energy score)
  --variant weighted : sum_e w(x_o,e) ES_e, large events upweighted
                       (bias-targeting: defeats the small-event "bulk veto")

Usage: .venv/bin/python scripts/phase2_gbi.py --variant plain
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

from _common import metrics_block, pred_plot
from npe_oddrin import gbi, simbank
from npe_oddrin.config import OUTPUT_DIR, PARAM_NAMES, UNIFORM_BOUNDS
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.priors import Prior
from npe_oddrin.simulator import MortalitySimulator

BETA_GRID = [0.01, 0.0316, 0.1, 0.316, 1.0, 3.16]


def coverage_at(post, theta_star, half):
    """Fraction of dims whose central (1-2*half) interval covers theta_star."""
    q = (post < theta_star[None, :]).float().mean(0)
    return ((q >= half) & (q <= 1 - half)).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["plain", "weighted"], default="plain")
    ap.add_argument("--loss", choices=["energy", "mmd"], default="energy",
                    help="energy score (ABC-SMC-equivalent) or bounded RBF-MMD")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--n-cal", type=int, default=60)
    ap.add_argument("--post-samples", type=int, default=4000)
    args = ap.parse_args()
    tag = "gbi" if args.loss == "energy" else "mmd"
    name = f"npe_{tag}" if args.variant == "plain" else f"npe_{tag}w"

    events = load_events_cached()
    sim = MortalitySimulator(events)
    transform = ParamTransform(12, UNIFORM_BOUNDS)

    # --- banks -------------------------------------------------------------
    bank = simbank.load()
    n_bank = bank["theta"].shape[0]
    gbi.build_pair_bank(events, bank["theta"])
    pair = gbi.load_pair_bank(n_bank)
    print(f"banks: {n_bank} sims x2 draws", flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_event_all = sim.poly_event_index("All")
    poly_is_train, ev_idx_tr = gbi.renumber_events(poly_event_all, train_ev_mask)
    n_ev = int(train_ev_mask.sum())

    poly1_tr = bank["poly"][:, poly_is_train].contiguous()
    poly2_tr = pair["poly2"][:, poly_is_train].contiguous()
    total1_tr = bank["total"][:, train_ev_mask].contiguous()
    theta = bank["theta"]

    bandwidth = None
    if args.loss == "mmd":
        bandwidth = gbi.median_bandwidth(poly1_tr, ev_idx_tr, n_ev)
        print(f"RBF median bandwidth per event: mean {bandwidth.mean():.3f} "
              f"(min {bandwidth.min():.3f}, max {bandwidth.max():.3f})", flush=True)

    # --- 1. train the amortised cost network -------------------------------
    net = gbi.CostNetwork(events, subset="Train", dim=12, transform=transform)
    t0 = time.time()
    hist = gbi.train_cost_net(net, theta, poly1_tr, poly2_tr, total1_tr,
                              ev_idx_tr, n_ev, args.variant, kind=args.loss,
                              bandwidth=bandwidth, max_epochs=args.epochs,
                              patience=args.patience)
    print(f"cost net trained in {(time.time()-t0)/60:.1f} min, "
          f"best val {hist['best_val']:.4f}", flush=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_loss.png", dpi=130)
    plt.close(fig)

    post_engine = gbi.GBIPosterior(net, transform)

    # --- observed data (condition on train events) -------------------------
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    poly_x_o = log_poly[train_poly][None, :]
    event_x_o = log_total[train_ev][None, :]
    ctx_o = net.context(poly_x_o, event_x_o)

    # --- 2. calibrate beta on simulated observations -----------------------
    torch.manual_seed(7)
    theta_cal = Prior().sample(args.n_cal)
    cal_out = sim.simulate(theta_cal, subset="All")
    cal_poly_tr = cal_out["poly"][:, poly_is_train]
    cal_total_tr = cal_out["total"][:, train_ev_mask]

    cov_rows = []
    for beta in BETA_GRID:
        c50 = c90 = c95 = 0.0
        for k in range(args.n_cal):
            ctx = net.context(cal_poly_tr[k:k + 1], cal_total_tr[k:k + 1])
            post = post_engine.sample(ctx, beta, n_chains=120, n_iter=2500,
                                      burn=1000, thin=5, seed=k)
            c50 += coverage_at(post, theta_cal[k], 0.25)
            c90 += coverage_at(post, theta_cal[k], 0.05)
            c95 += coverage_at(post, theta_cal[k], 0.025)
        m = args.n_cal
        cov_rows.append((beta, c50 / m, c90 / m, c95 / m))
        print(f"beta {beta:.4g}: cov50 {c50/m:.3f} cov90 {c90/m:.3f} "
              f"cov95 {c95/m:.3f}", flush=True)

    beta_star = min(cov_rows, key=lambda r: abs(r[2] - 0.90))[0]
    print(f"chosen beta = {beta_star} (cov90 nearest 0.90)", flush=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    b = [r[0] for r in cov_rows]
    for j, lvl in zip((1, 2, 3), (0.50, 0.90, 0.95)):
        ax.plot(b, [r[j] for r in cov_rows], "o-", label=f"{lvl:.0%} nominal")
        ax.axhline(lvl, ls=":", lw=0.8, color="grey")
    ax.axvline(beta_star, color="k", ls="--", lw=1, label=f"beta*={beta_star}")
    ax.set_xscale("log"); ax.set_xlabel("beta"); ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_calib.png", dpi=130)
    plt.close(fig)

    # --- 3. sample generalized posterior at the real observation -----------
    post = post_engine.sample(ctx_o, beta_star, n_chains=400,
                              n_iter=args.post_samples // 40 + 3000, burn=3000,
                              thin=5, seed=123)
    print(f"posterior: {post.shape[0]} samples", flush=True)

    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for k in range(12):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    fig.suptitle(f"{name}: generalized posterior (beta={beta_star})")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_posteriors.png", dpi=140)
    plt.close(fig)

    # --- 4. validate c_psi against Monte-Carlo energy score ----------------
    val_theta = torch.cat([Prior().sample(60), post[torch.randperm(post.shape[0])[:60]]])
    xo_tr = log_poly[train_poly]
    mc, pred_c = [], []
    for th in val_theta:
        d = sim.simulate(th[None, :].expand(40, -1), subset="All")
        pv = d["poly"][:, poly_is_train]
        pairs = [gbi.cost_labels(pv[2 * i:2 * i + 1], pv[2 * i + 1:2 * i + 2],
                                 xo_tr[None, :], ev_idx_tr, n_ev, args.variant,
                                 kind=args.loss, bandwidth=bandwidth)
                 for i in range(20)]
        mc.append(torch.cat(pairs).mean().item())
        pred_c.append(net.cost_given_ctx(th[None, :], ctx_o).item())
    mc, pred_c = np.array(mc), np.array(pred_c)
    r = np.corrcoef(mc, pred_c)[0, 1]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(mc, pred_c, s=12, alpha=0.6)
    lim = [min(mc.min(), pred_c.min()), max(mc.max(), pred_c.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Monte-Carlo energy-score cost (40 sims)")
    ax.set_ylabel("amortised c_psi")
    ax.set_title(f"{name}: cost validation, r={r:.3f}")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_costcheck.png", dpi=140)
    plt.close(fig)
    print(f"cost-net validation: Pearson r = {r:.3f}", flush=True)

    # --- 5. predictive + metrics ------------------------------------------
    torch.manual_seed(11)
    pred = sim.simulate(post[:1000], subset="All")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pred["total"].numpy(),
              train_ev.numpy(), f"{name} -- TOTAL")
    pred_plot(axes[1], log_poly.numpy(), pred["poly"].numpy(),
              train_poly.numpy(), f"{name} -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{name}_metrics.txt", "w") as fh:
        fh.write(f"GBI loss={args.loss}, variant={args.variant}, bank {n_bank} "
                 f"x2 draws ({2*n_bank} sims), beta*={beta_star}\n")
        if bandwidth is not None:
            fh.write(f"RBF bandwidth per event: mean {bandwidth.mean():.3f} "
                     f"(min {bandwidth.min():.3f}, max {bandwidth.max():.3f})\n")
        fh.write(f"cost-net best val MSE {hist['best_val']:.4f}, "
                 f"MC-validation r {r:.3f}\n\ncoverage calibration:\n")
        fh.write("  beta       cov50  cov90  cov95\n")
        for bt, a, c, d in cov_rows:
            fh.write(f"  {bt:<9.4g}  {a:.3f}  {c:.3f}  {d:.3f}\n")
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
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pred["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_poly.parquet")
    print("done:", name, flush=True)


if __name__ == "__main__":
    main()
