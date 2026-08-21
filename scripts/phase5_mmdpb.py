"""Phase 5 (c) -- MMD Posterior Bootstrap
(Dellaporta, Knoblauch, Damoulas & Briol, AISTATS 2022) on the amortised cost.

Each posterior draw is an independent minimum-MMD estimate under randomly
re-weighted data:

    w^(b) ~ Dir(1,...,1)        (alpha = 0: the Bayesian bootstrap)
    theta^(b) = argmin_theta  sum_e w_e^(b) c_psi(theta, x_o)_e

with c_psi the per-event cost network trained by phase5_ace.py. There is NO
temperature, which is the point: the GBI arc showed that a coverage-calibrated
beta on a saturating cost surface buys robustness only by making the posterior
diffuse. Here the spread comes from the weight randomisation, so the posterior
is as sharp as the estimator's sampling variability and as robust as the kernel.

Run phase5_ace.py first (this needs cache/ace_<tag>.pt).

Usage:
    python scripts/phase5_mmdpb.py --cost ace_mmd
    python scripts/phase5_mmdpb.py --cost ace_mmd --alpha-dp 100   # DP centering
                                   # on the prior predictive (alpha > 0)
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

from _phase5 import Setup, finalize
from npe_oddrin import ace, mmdpb
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default="ace_mmd",
                    help="cost-net name under cache/ (written by phase5_ace.py)")
    ap.add_argument("--variant", choices=["base", "t"], default="base")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--alpha-dp", type=float, default=0.0,
                    help="DP concentration; 0 = Bayesian bootstrap (paper default)")
    ap.add_argument("--pseudo-pool", type=int, default=64,
                    help="prior-predictive contexts forming the centering "
                         "measure when --alpha-dp > 0")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--prior-weight", type=float, default=0.0,
                    help="optional MAP-style -log pi(theta) penalty; NPL "
                         "replaces the prior with the centering measure, so 0 "
                         "is the faithful setting")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or ("npe_mmdpb" if args.alpha_dp <= 0
                         else f"npe_mmdpb_a{args.alpha_dp:g}".replace(".", "p"))

    s = Setup(variant=args.variant, max_sims=args.max_sims,
              load_bank=args.alpha_dp > 0 or not args.no_validate)
    net, meta = ace.load_cost_net(s.events, args.cost)
    print(f"cost net {args.cost}: {meta}", flush=True)
    if meta.get("loss") == "energy":
        print("! warning: this cost is the UNBOUNDED energy score. The paper's "
              "robustness theory needs a bounded kernel (Standing Assumption 1)"
              " -- prefer a cost trained with --loss mmd.", flush=True)

    ctx_o = net.context(s.poly_x_o, s.event_x_o)

    pseudo_tok = pseudo_pool = None
    if args.alpha_dp > 0:
        idx = torch.randperm(s.n_bank)[:args.pseudo_pool]
        with torch.no_grad():
            pseudo_tok, pseudo_pool = net.embedding(s.poly_tr[idx],
                                                    s.total_tr[idx])
        print(f"centering measure: {args.pseudo_pool} prior-predictive contexts",
              flush=True)

    boot = mmdpb.MMDPosteriorBootstrap(net, s.transform, ctx_o, prior=s.prior)
    t0 = time.time()
    out = boot.run(n_rep=args.reps, alpha_dp=args.alpha_dp,
                   pseudo_tokens=pseudo_tok, pseudo_pooled=pseudo_pool,
                   steps=args.steps, lr=args.lr, n_restarts=args.restarts,
                   prior_weight=args.prior_weight, seed=0)
    mins = (time.time() - t0) / 60
    theta = out["theta"]
    print(f"{args.reps} bootstrap replicates in {mins:.2f} min "
          f"({args.reps / max(mins * 60, 1e-9):.0f} draws/s)", flush=True)

    # the un-randomised estimator: argmin under uniform weights -- the centre
    # the bootstrap spreads around, and the sanity check that the optimiser
    # lands somewhere sensible before any randomisation is added
    point = boot.run(n_rep=1, steps=args.steps, lr=args.lr,
                     n_restarts=args.restarts, prior_weight=args.prior_weight,
                     seed=7, verbose=False,
                     w_fixed=torch.full((1, s.n_ev), 1.0 / s.n_ev))

    # --- surrogate check ----------------------------------------------------
    val = None
    if not args.no_validate:
        h2 = None
        if meta.get("loss", "mmd") == "mmd":
            base = ace.median_bandwidths(s.poly_tr, s.ev_idx_tr, s.n_ev,
                                         scales=(1.0,))
            h2 = (base * torch.tensor(meta.get("bw_scales", list(ace.BW_SCALES)),
                                      dtype=base.dtype)[None, :]) ** 2
        val = mmdpb.validate_against_simulator(
            s.sim, theta, out["w"], s.log_poly[s.train_poly], s.ev_idx_tr,
            s.n_ev, net, ctx_o, kind=meta.get("loss", "mmd"), h2=h2,
            n_draws=8, n_check=40, poly_is_train=s.poly_is_train)
        print(f"surrogate vs Monte-Carlo weighted score: r = {val['r']:.4f}",
              flush=True)

    # --- objective spread ---------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(out["obj"].numpy(), bins=50, alpha=0.85)
    axes[0].set_xlabel("weighted MMD objective at the argmin")
    axes[0].set_ylabel("replicates")
    if val is not None:
        axes[1].scatter(val["mc"].numpy(), val["surrogate"].numpy(), s=14,
                        alpha=0.6)
        lim = [float(min(val["mc"].min(), val["surrogate"].min())),
               float(max(val["mc"].max(), val["surrogate"].max()))]
        axes[1].plot(lim, lim, "k--", lw=1)
        axes[1].set_xlabel("Monte-Carlo weighted score")
        axes[1].set_ylabel("amortised surrogate")
        axes[1].set_title(f"r = {val['r']:.3f}", fontsize=9)
    fig.suptitle(f"{name}: posterior bootstrap diagnostics")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_{name}_diagnostics.png", dpi=140)
    plt.close(fig)

    extra = [
        f"cost network                 {args.cost} {meta}",
        f"replicates                   {args.reps} in {mins:.2f} min",
        f"DP concentration alpha       {args.alpha_dp} "
        f"({'Bayesian bootstrap' if args.alpha_dp <= 0 else 'prior-predictive centering'})",
        f"inner optimiser              Adam, {args.steps} steps x "
        f"{args.restarts} restarts, lr {args.lr}",
        f"mean per-dim posterior sd    {mmdpb.effective_spread(theta):.4f}",
        f"objective at argmin          mean {out['obj'].mean():.5f} "
        f"(sd {out['obj'].std():.5f})",
    ]
    if val is not None:
        extra.append(f"surrogate vs MC Pearson r    {val['r']:.4f}")
    extra += ["", "uniform-weight point estimate (no randomisation):"]
    for k in range(theta.shape[1]):
        pn = s.param_names[k] if k < len(s.param_names) else f"p{k}"
        extra.append(f"  {pn:22s} {float(point['theta'][0, k]):+.3f}")
    extra += ["", "posterior-bootstrap quantiles [5%, 50%, 95%]:",
              mmdpb.bootstrap_diagnostics(theta, s.param_names)]

    m = finalize(name, theta, s,
                 header=("MMD posterior bootstrap (Dellaporta et al. 2022) over "
                         "the amortised per-event cost. No temperature: spread "
                         "comes from Dirichlet re-weighting of the 113 training "
                         "events. Caveat: the DP-conjugacy derivation assumes "
                         "iid data; events are independent but NOT identically "
                         "distributed, so this is the loss-likelihood bootstrap "
                         "of Lyddon, Walker & Holmes (2019) applied to a "
                         "sum-of-losses M-estimator."),
                 extra_lines=extra, param_names=s.param_names)

    # The bootstrap itself needs ZERO new simulations, so its budget IS the cost
    # network's. Recorded here so phase5_compare.budget_of finds it.
    torch.save({"meta": {"n_sims": meta.get("n_sims"), "cost": args.cost,
                         "reps": args.reps, "alpha_dp": args.alpha_dp,
                         "minutes": mins, "method": "mmd-posterior-bootstrap"}},
               CACHE_DIR / f"{name}.pt")

    pd.DataFrame({"weights": out["w"].numpy().tolist(),
                  "objective": out["obj"].numpy()}).to_parquet(
        OUTPUT_DIR / f"phase5_{name}_bootstrap_weights.parquet")
    pd.DataFrame([{"name": name, "reps": args.reps, "alpha_dp": args.alpha_dp,
                   "minutes": mins, "spread": mmdpb.effective_spread(theta),
                   "surrogate_r": (val or {}).get("r", np.nan), **m}]).to_csv(
        OUTPUT_DIR / f"phase5_{name}_summary.csv", index=False)
    print(f"saved phase5_{name}_* outputs")


if __name__ == "__main__":
    main()
