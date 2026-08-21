"""Phase 5 (d) -- amortised generalized Bayes via NPE
(Sun, Nicholls & Lee, ICML 2026): one (x, beta)-conditioned neural posterior for
the whole power-posterior family pi(theta) p(x|theta)^beta.

Route B (default) reuses the existing bank with self-normalised importance
weights from a learned likelihood ratio -- ZERO new simulations. Route A learns
the joint score and synthesises tempered pairs by annealed Langevin on the
summary space. Both end with a single beta-conditioned flow, so the whole
robustness curve is one forward pass per beta and the temperature can be chosen
after training rather than before.

Why this matters for ODDRIN: the study's champion (npe_student) is a
likelihood-trained flow, and beta < 1 is the robustness dial for that family --
the one knob the GBI/scoring-rule work could never reach, because it tempers a
cost rather than the likelihood.

Usage:
    python scripts/phase5_powerpost.py                       # Route B, conditional
    python scripts/phase5_powerpost.py --weights global      # the paper's SNIS
    python scripts/phase5_powerpost.py --route a             # score-based synthesis
    python scripts/phase5_powerpost.py --ess-only            # just the diagnostic
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from _phase5 import Setup, finalize, heldout_crps, sbc_coverage
from npe_oddrin import powerpost as pp
from npe_oddrin import rnpe
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.embedding import HierarchicalEmbedding


# fixed seed for every posterior draw, so the `npe_pp` row is bit-identical to
# whichever `npe_pp_b<beta>` row was selected
POST_SEED = 4242


def summaries_of(poly, total, ev_idx, n_ev, dequant_seed=None):
    """(N, 2E) per-event [log total, log largest polygon], dequantised.

    Dequantisation matters: these are log(count + 10) of integer counts with a
    large atom at zero, and a density model fitted to that diverges (PHASE_LOG,
    "BUG (2026-08-10)").
    """
    s = rnpe.build_summaries(poly, total, ev_idx, n_ev)      # (N, E, 2)
    s = s.reshape(s.shape[0], -1)
    return rnpe.dequantise(s, seed=dequant_seed)


def sample_beta_posterior(model, ctx, beta, n):
    return model.sample_ctx(n, ctx, beta)


def evaluate_betas(model, s, ctx_fn, betas, n_post, tag, header_extra, args):
    """Score every beta on the same footing; return the sweep table."""
    rows = []
    for beta in betas:
        def sample_fn(p, t, n, _b=beta):
            return model.sample_ctx(n, ctx_fn(p, t), _b)

        c50, c90, c95 = sbc_coverage(sample_fn, s, n_obs=args.sbc_obs,
                                     n_draw=300)
        ho = heldout_crps(sample_fn, s, n_obs=args.crps_obs,
                          n_draw=args.crps_draws)
        # seed the posterior draw so the per-beta rows and the selected-beta
        # row in finish() are the SAME sample, not two Monte-Carlo replicates
        torch.manual_seed(POST_SEED)
        post = model.sample_ctx(n_post, ctx_fn(s.poly_x_o, s.event_x_o), beta)
        name = f"{tag}_b{beta:g}".replace(".", "p")
        m = finalize(name, post, s,
                     header=f"{header_extra}\nbeta = {beta}",
                     extra_lines=[
                         f"held-out predictive poly-CRPS  {ho:.4f}",
                         f"SBC coverage 50/90/95          {c50:.3f} {c90:.3f} {c95:.3f}",
                     ],
                     n_pred=args.n_pred, param_names=s.param_names,
                     plot_posterior=False)
        rows.append({"beta": beta, "name": name, "ho_crps": ho,
                     "sbc_cov50": c50, "sbc_cov90": c90, "sbc_cov95": c95, **m})
    return rows


# ===========================================================================
# Route B
# ===========================================================================

def route_b(args, s):
    tag = "npe_pp" if args.weights == "conditional" else "npe_ppg"
    ratio_path = CACHE_DIR / f"nre_{s.variant}.pt"

    net = pp.RatioNetwork(s.events, subset="Train", dim=s.dim,
                          transform=s.transform)
    if ratio_path.exists() and not args.retrain_nre:
        ck = torch.load(ratio_path, weights_only=False)
        net.load_state_dict(ck["state"])
        nre_hist = ck["hist"]
        print(f"loaded ratio net {ratio_path.name} "
              f"(val acc {nre_hist['best_acc']:.3f})", flush=True)
    else:
        print("training ratio net (NRE)...", flush=True)
        nre_hist = pp.train_ratio_net(net, s.theta, s.poly_tr, s.total_tr,
                                      max_epochs=args.nre_epochs,
                                      patience=args.patience)
        torch.save({"state": net.state_dict(), "hist": nre_hist}, ratio_path)

    rows, diag = pp.ess_report(net, s.theta, s.poly_tr, s.total_tr, args.betas,
                               pool_size=args.pool, n_ctx=256)
    print(f"\nlog-ratio spread across bank draws: sd {diag['logr_sd']:.1f} nats, "
          f"range {diag['logr_range']:.1f}")
    print("beta   ESS(global)/256   ESS(conditional)/%d" % args.pool)
    for r in rows:
        print(f"{r['beta']:<6.3g} {r['ess_global']:14.1f}   "
              f"{r['ess_conditional']:14.1f}")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"phase5_{tag}_ess.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["beta"] for r in rows], [r["ess_global"] / 256 for r in rows],
            "o-", label="global (paper)")
    ax.plot([r["beta"] for r in rows],
            [r["ess_conditional"] / args.pool for r in rows], "s-",
            label="conditional (ours)")
    ax.set_yscale("log"); ax.set_xlabel("beta")
    ax.set_ylabel("relative effective sample size")
    ax.axvline(1.0, ls="--", lw=1, color="k")
    ax.legend(fontsize=8)
    ax.set_title("SNIS weight degeneracy vs temperature")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_{tag}_ess.png", dpi=140)
    plt.close(fig)
    if args.ess_only:
        return

    model = pp.BetaNPE(HierarchicalEmbedding(s.events, subset="Train",
                                             d_out=128, use_poly=True),
                       dim=s.dim, transform=s.transform)
    t0 = time.time()
    hist = pp.train_beta_npe_snis(model, net, s.theta, s.poly_tr, s.total_tr,
                                  betas=args.betas, mode=args.weights,
                                  pool_size=args.pool, batch=args.batch,
                                  contexts_per_epoch=args.contexts,
                                  max_epochs=args.epochs,
                                  patience=args.patience)
    mins = (time.time() - t0) / 60
    print(f"beta-NPE trained in {mins:.1f} min, best val {hist['best_val']:.4f}",
          flush=True)
    pp.save_beta_npe(model, CACHE_DIR / f"{tag}.pt",
                     meta={"route": "B", "weights": args.weights,
                           "betas": args.betas, "n_sims": s.n_bank,
                           "variant": s.variant, "minutes": mins,
                           "nre_val_acc": nre_hist["best_acc"]})

    def ctx_fn(p, t):
        with torch.no_grad():
            return model.context(p, t)[0]

    header = (f"Amortised power posterior (Sun, Nicholls & Lee), Route B, "
              f"weights={args.weights}, bank {s.n_bank} sims (no new "
              f"simulations), NRE val acc {nre_hist['best_acc']:.3f}.")
    sweep = evaluate_betas(model, s, ctx_fn, args.betas, args.post_samples,
                           tag, header, args)
    finish(sweep, model, s, ctx_fn, tag, header, args, mins,
           extra=[f"NRE validation accuracy {nre_hist['best_acc']:.3f}",
                  f"log-ratio sd across bank draws {diag['logr_sd']:.1f} nats",
                  "ESS table:",
                  "  beta   ESS_global/256  ESS_conditional/%d" % args.pool,
                  *[f"  {r['beta']:<6.3g} {r['ess_global']:12.1f}  "
                    f"{r['ess_conditional']:12.1f}" for r in rows]])


# ===========================================================================
# Route A
# ===========================================================================

def route_a(args, s):
    tag = "npe_ppa"
    print("Route A: summary-space tempered-joint synthesis", flush=True)
    s_bank = summaries_of(s.poly_tr, s.total_tr, s.ev_idx_tr, s.n_ev,
                          dequant_seed=0)
    s_mean, s_std = s_bank.mean(0), s_bank.std(0).clamp_min(1e-6)
    s_std_bank = (s_bank - s_mean) / s_std
    z, _ = s.transform.forward(s.theta)
    z_mean, z_std = z.mean(0), z.std(0).clamp_min(1e-6)
    v = torch.cat([(z - z_mean) / z_std, s_std_bank], dim=1)
    print(f"joint score model over {v.shape[1]} dims "
          f"({s.dim} theta + {s_bank.shape[1]} summary)", flush=True)

    score = pp.JointScoreNet(v.shape[1], hidden=args.score_hidden)
    t0 = time.time()
    sh = pp.train_score_net(score, v, max_epochs=args.score_epochs,
                            patience=args.patience)
    print(f"score net trained in {(time.time()-t0)/60:.1f} min, "
          f"best val {sh['best_val']:.4f}", flush=True)

    thetas, summs, betas_col = [], [], []
    for beta in args.betas:
        vt = pp.anneal_langevin(score, s.transform, s.dim, args.synth, beta,
                                z_std=z_std, z_mean=z_mean,
                                n_steps=args.langevin_steps, seed=int(beta * 97))
        zt = vt[:, :s.dim] * z_std + z_mean
        thetas.append(s.transform.inverse(zt))
        summs.append(vt[:, s.dim:] * s_std + s_mean)
        betas_col.append(torch.full((args.synth,), float(beta)))
        print(f"  synthesised {args.synth} pairs at beta={beta}", flush=True)
    theta_syn = torch.cat(thetas)
    s_syn = torch.cat(summs)
    b_syn = torch.cat(betas_col)

    model = pp.BetaNPE(pp.SummaryEncoder(s_bank.shape[1]), dim=s.dim,
                       transform=s.transform)
    t0 = time.time()
    hist = pp.train_beta_npe_pairs(model, theta_syn, s_syn, b_syn,
                                   max_epochs=args.epochs,
                                   patience=args.patience)
    mins = (time.time() - t0) / 60
    pp.save_beta_npe(model, CACHE_DIR / f"{tag}.pt",
                     meta={"route": "A", "betas": args.betas,
                           "n_sims": s.n_bank, "variant": s.variant,
                           "minutes": mins, "score_val": sh["best_val"]})

    def ctx_fn(p, t):
        sm = summaries_of(p, t, s.ev_idx_tr, s.n_ev, dequant_seed=1)
        with torch.no_grad():
            return model.context(sm)[0]

    header = ("Amortised power posterior, Route A (learned joint score + "
              "annealed Langevin synthesis). Conditioned on per-event SUMMARIES "
              "(log total, log largest polygon), not the raw polygon vector: "
              "Langevin in ~1200 dims of discrete log-counts synthesises points "
              "off the simulator manifold. Comparable to the rnpe rows, not to "
              "the fully-conditioned ones.")
    sweep = evaluate_betas(model, s, ctx_fn, args.betas, args.post_samples,
                           tag, header, args)
    finish(sweep, model, s, ctx_fn, tag, header, args, mins,
           extra=[f"score-net best val DSM loss {sh['best_val']:.4f}",
                  f"synthesised pairs per beta   {args.synth}",
                  f"Langevin steps per sigma     {args.langevin_steps}"])


# ===========================================================================

def finish(sweep, model, s, ctx_fn, tag, header, args, mins, extra=()):
    df = pd.DataFrame(sweep)
    df.to_csv(OUTPUT_DIR / f"phase5_{tag}_betasweep.csv", index=False)
    best = min(sweep, key=lambda r: r["ho_crps"])
    beta_star = best["beta"]
    print(f"\nchosen beta = {beta_star} (min held-out predictive CRPS)")

    torch.manual_seed(POST_SEED)
    post = model.sample_ctx(args.post_samples,
                            ctx_fn(s.poly_x_o, s.event_x_o), beta_star)
    finalize(tag, post, s,
             header=f"{header}\nSelected beta* = {beta_star} by held-out "
                    f"predictive poly-CRPS. Training {mins:.1f} min.",
             extra_lines=[*extra, "",
                          "beta sweep:",
                          "  beta   ho_CRPS  cov50  cov90  ev_CRPS  poly_CRPS  "
                          "poly_big",
                          *[f"  {r['beta']:<6.3g} {r['ho_crps']:.4f}  "
                            f"{r['sbc_cov50']:.3f}  {r['sbc_cov90']:.3f}  "
                            f"{r['ev_crps']:.4f}   {r['poly_crps']:.4f}   "
                            f"{r.get('poly_resid_big', float('nan')):+.2f}"
                            for r in sweep]],
             n_pred=args.n_pred, param_names=s.param_names)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(df.beta, df.ho_crps, "o-")
    axes[0].set_ylabel("held-out predictive poly-CRPS")
    axes[1].plot(df.beta, df.sbc_cov90, "o-")
    axes[1].axhline(0.90, ls=":", color="grey")
    axes[1].set_ylabel("SBC 90% coverage")
    if "poly_resid_big" in df:
        axes[2].plot(df.beta, df.poly_resid_big, "o-", color="tab:red")
        axes[2].axhline(0, ls=":", color="grey")
        axes[2].set_ylabel("test poly resid (y>100)")
    for ax in axes:
        ax.set_xlabel("beta")
        ax.axvline(1.0, ls="--", lw=1, color="k")
        ax.axvline(beta_star, ls="-", lw=1, color="tab:green", alpha=0.6)
    fig.suptitle(f"{tag}: power-posterior temperature curve "
                 "(black = standard Bayes, green = selected)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase5_{tag}_betasweep.png", dpi=140)
    plt.close(fig)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=["b", "a", "both"], default="b")
    ap.add_argument("--weights", choices=["conditional", "global"],
                    default="conditional")
    ap.add_argument("--betas", type=float, nargs="+",
                    default=list(pp.DEFAULT_BETAS))
    ap.add_argument("--variant", choices=["base", "t"], default="base")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--pool", type=int, default=128,
                    help="theta-pool size for the conditional weighting")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--contexts", type=int, default=8192,
                    help="contexts visited per epoch (the conditional loss is "
                         "pool_size x more expensive per context)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--nre-epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--sbc-obs", type=int, default=30)
    ap.add_argument("--crps-obs", type=int, default=12)
    ap.add_argument("--crps-draws", type=int, default=200)
    ap.add_argument("--retrain-nre", action="store_true")
    ap.add_argument("--ess-only", action="store_true",
                    help="print the SNIS degeneracy diagnostic and stop")
    # Route A
    ap.add_argument("--score-epochs", type=int, default=200)
    ap.add_argument("--score-hidden", type=int, default=512)
    ap.add_argument("--synth", type=int, default=20000,
                    help="synthesised pairs per beta")
    ap.add_argument("--langevin-steps", type=int, default=60)
    args = ap.parse_args()

    s = Setup(variant=args.variant, max_sims=args.max_sims)
    print(f"bank: {s.n_bank} sims, dim {s.dim}, {s.n_ev} train events",
          flush=True)
    if args.route in ("b", "both"):
        route_b(args, s)
    if args.route in ("a", "both"):
        route_a(args, s)


if __name__ == "__main__":
    main()
