"""Phase 2 (ii) -- Robust NPE via spike-and-slab denoising (Ward et al. 2022).

Summaries: per train event [log(total+10), log(top polygon+10)] -> 226 dims.
Pipeline:
  1. summary-conditioned NPE q(theta | s)   (embedding, 2 event channels)
  2. marginal flow p(s) over standardised bank summaries
  3. MCMC denoising of the real observation y -> p(s | y) with per-dim
     contamination indicators
  4. robust posterior E_{s|y} q(theta | s); compare with the non-robust
     q(theta | y) from the same summary NPE.

Usage: .venv/bin/python models/rnpe_summaries.py --max-sims 50000
"""
import argparse
import sys
import time
from pathlib import Path



import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from oddrin_npe.workflows.summary_diagnostics import metrics_block, pred_plot
from oddrin_npe.simulation import bank as simbank
from oddrin_npe.core.config import CACHE_DIR, OUTPUT_DIR, PARAM_NAMES
from oddrin_npe.core.data import load_events_cached, observed_vectors
from oddrin_npe.strategies.npe import NPEModel, save_model, train_npe, load_model
from oddrin_npe.strategies.rnpe import (MarginalFlow, SpikeSlabDenoiser, atom_mass,
                             build_summaries as build_two_summaries, dequantise, ess, split_rhat,
                             train_marginal_flow)
from oddrin_npe.simulation.mortality import MortalitySimulator


# Bumped whenever a change invalidates cached stages. "dedup1" = the
# de-duplicated, dequantised summaries of PHASE_LOG "BUG (2026-08-10)";
# checkpoints written before that carry no tag at all, which is how they are
# told apart from a legitimately resumable run.
FIX_TAG = "dedup1"
SUMMARY_CHANNELS = 2


def build_summaries(poly_x, event_x, poly_event_idx, n_events):
    """Report summaries; the optional mean is log(mean raw count + 10).

    Two-channel mode retains the original total/max implementation. The
    three-channel alternative is reconstructed from the report description;
    its original historical runner was not found in the archived sources.
    """
    pair = build_two_summaries(poly_x, event_x, poly_event_idx, n_events)
    if SUMMARY_CHANNELS == 2:
        return pair
    count = (poly_x.exp() - 10.0).clamp_min(0.0)
    total = torch.zeros(len(count), n_events, dtype=count.dtype)
    total.index_add_(1, poly_event_idx, count)
    sizes = torch.bincount(poly_event_idx, minlength=n_events).clamp_min(1)
    mean = torch.log(total / sizes[None, :] + 10.0)
    return torch.stack([event_x, mean, pair[:, :, 1]], dim=-1)



def _cached_stage(path, n_bank, what):
    """Reuse a cached stage only if it was fitted on THIS bank, post-fix.

    Both stages are bank-specific, and the ones on disk from before the
    de-duplication + dequantisation fixes are unusable. The marginal flow fails
    loudly on its own -- its dimension changed from 226 to 159 -- but the
    summary NPE's shape did not, so a stale checkpoint would load in silence
    and be one trained on degenerate, non-dequantised summaries. Its recorded
    n_sims is not enough to catch that (the stale one says 61440, a perfectly
    legal budget), hence the explicit tag. A checkpoint matching on both is
    what makes an interrupted pod run resumable.
    """
    if not path.exists():
        return None
    ckpt = torch.load(path, weights_only=True)
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    if meta.get("fix") == FIX_TAG and meta.get("n_sims") == n_bank:
        return ckpt
    why = (f"pre-fix (no '{FIX_TAG}' tag): degenerate summaries, no "
           f"dequantisation" if meta.get("fix") != FIX_TAG else
           f"fitted on {meta.get('n_sims')} sims, this run has {n_bank}")
    raise SystemExit(
        f"refusing to reuse {path.name} ({what}): {why}.\n"
        f"Delete it, or use a fresh --name, then re-run.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--channels", type=int, choices=(2,3), default=2,
                    help="2=total/max; 3=total/mean/max (reconstructed from report)")
    ap.add_argument("--bank", type=Path, help="Optional Gaussian simulation bank")
    ap.add_argument("--name", default="rnpe")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--chains", type=int, default=16)
    # The 6000/2500 run of 2026-08-14 had not converged: the pCN log-likelihood
    # was still climbing at the last iteration in all three chains, they sat at
    # different levels (187/198/211), and beta had adapted down to ~0.04.
    # Running longer was the WRONG fix -- see phase6_rnpe.py defect (d). pCN's
    # step size is forced down by the number of dims sitting inside the spike,
    # so its autocorrelation time grows with D no matter the budget. Default is
    # now the same z-marginalised base-space HMC used in phase 6, validated
    # against exact quadrature by legacy/phase6_hmc_check.py. `--sampler pcn`
    # reproduces the old behaviour for comparison.
    ap.add_argument("--sampler", choices=("hmc", "pcn"), default="hmc")
    ap.add_argument("--draws", type=int, default=2000,
                    help="HMC: post-warmup draws per chain")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--leapfrog", type=int, default=24)
    ap.add_argument("--hmc-device", default=None)
    ap.add_argument("--iters", type=int, default=40000, help="pCN only")
    ap.add_argument("--burn", type=int, default=20000, help="pCN only")
    ap.add_argument("--rho0", type=float, default=0.1)
    ap.add_argument("--deq-seed", type=int, default=0,
                    help="seed for the U(0,1) dequantisation of the bank")
    ap.add_argument("--n-pred", type=int, default=1000,
                    help="posterior draws pushed through the simulator")
    ap.add_argument("--mf-epochs", type=int, default=150)
    ap.add_argument("--mf-patience", type=int, default=12)
    args = ap.parse_args()
    global SUMMARY_CHANNELS, FIX_TAG
    SUMMARY_CHANNELS = args.channels
    if args.channels == 3:
        FIX_TAG = "report_three_channels_v1"
        args.name += "_three_channels"

    events = load_events_cached()
    bank = simbank.load(args.max_sims, bank_dir=args.bank)
    n_bank = bank["theta"].shape[0]
    print(f"bank: {n_bank} sims")

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    sim = MortalitySimulator(events)
    poly_is_train = train_ev_mask[sim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]
    poly_ev_train = sim.poly_event_index("Train")
    n_ev = int(train_ev_mask.sum())

    s_bank = build_summaries(poly_x, event_x, poly_ev_train, n_ev)  # (N,E,2)

    # 67 of the 113 train events have a single polygon covering the whole
    # event, so its top-polygon summary EQUALS the total identically -- 30% of
    # the 226 dims are exact duplicates. A duplicated coordinate makes p(s)
    # degenerate (supported on a lower-dimensional subspace), so the marginal
    # flow's log-density diverges instead of converging and the spike-and-slab
    # denoiser has no well-defined target. Drop the redundant copies.
    probe = min(n_bank, 2000)
    keep = torch.ones(n_ev, SUMMARY_CHANNELS, dtype=torch.bool)
    duplicate_of = torch.full((n_ev, SUMMARY_CHANNELS), -1, dtype=torch.long)
    for event in range(n_ev):
        for channel in range(1, SUMMARY_CHANNELS):
            for earlier in range(channel):
                if keep[event, earlier] and bool(torch.allclose(
                        s_bank[:probe, event, channel], s_bank[:probe, event, earlier],
                        atol=1e-6, rtol=0)):
                    keep[event, channel] = False
                    duplicate_of[event, channel] = earlier
                    break
    dup = ~keep[:, 1]
    keep_flat = keep.reshape(-1)
    print(f"summaries: {SUMMARY_CHANNELS*n_ev} coordinates -> {int(keep_flat.sum())} after duplicate removal")
    # integer counts -> discrete summaries; dequantise (see rnpe.py). Seeded,
    # so a resumed run puts the cached stages back on the scale they were
    # fitted on. The summary NPE is trained on the SAME dequantised scale the
    # denoiser emits samples in.
    s_deq = dequantise(s_bank, seed=args.deq_seed)
    s_flat = s_deq.reshape(n_bank, -1)[:, keep_flat]
    s_mean, s_sd = s_flat.mean(0), s_flat.std(0).clamp_min(1e-6)

    # Dequantisation is what makes p(s) a proper density, so check it worked
    # rather than assume it: every dim's largest single-value mass should now
    # be ~1/N, against a median of 42% on the raw integer counts.
    probe_am = min(n_bank, 20000)
    am = atom_mass(s_deq[:probe_am], keep_flat)
    print(f"atom mass after dequantisation ({probe_am} sims): "
          f"median {am.median():.5f}, max {am.max():.5f} (1/N = {1/probe_am:.5f})")
    if am.max() > 0.01:
        raise SystemExit("dequantisation failed: a summary dim still has an "
                         "atom, so the marginal flow's objective is unbounded")

    # --- 1. summary NPE ---
    npe_name = f"npe_{args.name}_summary"
    if _cached_stage(CACHE_DIR / f"{npe_name}.pt", n_bank, "summary NPE"):
        model = load_model(events, npe_name)
        print("loaded cached summary NPE")
    else:
        model = NPEModel(events, subset="Train", use_poly=False, event_channels=SUMMARY_CHANNELS)
        t0 = time.time()
        hist = train_npe(model, bank["theta"], None, s_deq,
                         max_epochs=args.epochs, patience=args.patience)
        print(f"summary NPE trained in {(time.time()-t0)/60:.1f} min, "
              f"best val {hist['best_val']:.4f}")
        save_model(model, npe_name, meta={"n_sims": n_bank, "fix": FIX_TAG})

    # --- 2. marginal flow over standardised summaries ---
    mf_path = CACHE_DIR / f"marginal_flow_{args.name}.pt"
    flow = MarginalFlow(dim=s_flat.shape[1])   # reduced (non-degenerate) dims
    ckpt = _cached_stage(mf_path, n_bank, "marginal flow")
    if ckpt is not None:
        flow.load_state_dict(ckpt["state"])
        flow.eval()
        print("loaded cached marginal flow")
    else:
        t0 = time.time()
        hist = []
        best = train_marginal_flow(flow, (s_flat - s_mean) / s_sd,
                                   epochs=args.mf_epochs,
                                   patience=args.mf_patience, hist_out=hist)
        print(f"marginal flow trained in {(time.time()-t0)/60:.1f} min, val {best:.3f}")
        # The diagnostic is bounded-vs-unbounded, not the sign of val: a flow
        # fitted to atoms keeps descending and stops on the patience counter
        # rather than on the data. Log the trajectory so that can be read off.
        print("val -log p(s) by epoch: " +
              " ".join(f"{v:.1f}" for v in hist[::5]))
        torch.save({"state": flow.state_dict(),
                    "meta": {"n_sims": n_bank, "fix": FIX_TAG,
                             "dim": s_flat.shape[1], "val": best,
                             "hist": hist}}, mf_path)

    # --- 3. denoise the real observation ---
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_s = build_summaries(log_poly[train_poly][None, :],
                          log_total[train_ev][None, :],
                          poly_ev_train, n_ev).reshape(1, -1)[0]
    y_s = dequantise(y_s, seed=args.deq_seed)
    y_std = (y_s[keep_flat] - s_mean) / s_sd

    den = SpikeSlabDenoiser(flow, y_std, rho0=args.rho0)
    if args.sampler == "hmc":
        out = den.run_hmc(n_draws=args.draws, warmup=args.warmup,
                          chains=args.chains, n_leapfrog=args.leapfrog,
                          seed=100, device=args.hmc_device)
        s_chains, z_chains = out["s_chains"], out["z_prob_chains"]
        print(f"HMC: accept {out['accept'].mean():.2f}, "
              f"flip accept {out['flip_accept']:.3f}, "
              f"divergences {int(out['divergences'].sum())}")
    else:
        all_s, per_chain = [], []
        for c in range(args.chains):
            o = den.run_pcn(n_iter=args.iters, burn=args.burn, thin=10,
                            seed=100 + c)
            all_s.append(o["s"])
            per_chain.append(o["z_prob"])
            print(f"chain {c}: {o['s'].shape[0]} samples, "
                  f"mean flags {o['z_prob'].sum():.1f}")
        s_chains, z_chains = torch.stack(all_s), torch.stack(per_chain)
        out = None
    s_samples = s_chains.reshape(-1, s_chains.shape[-1])   # (M, D) standardised
    z_prob = z_chains.mean(0)

    # Convergence, on continuous functionals rather than on set overlap.
    if s_chains.shape[0] > 1:
        rh, es = split_rhat(s_chains), ess(s_chains)
        print(f"convergence: R-hat max {float(rh.max()):.3f}, "
              f"ESS min {float(es.min()):.0f} / median {float(es.median()):.0f} "
              f"({s_chains.shape[0]} chains x {s_chains.shape[1]} draws)")
        if out is not None:
            print(f"  log-lik R-hat {float(split_rhat(out['loglik'])):.3f}, "
                  f"ESS {float(ess(out['loglik'])):.0f}")
        if float(rh.max()) >= 1.01 or float(es.min()) <= 400:
            print("  WARNING: not converged (want R-hat < 1.01, ESS > 400)",
                  flush=True)

    # Do the chains agree on WHICH dims, not just how many? Chains that agree
    # on the flagged set but differ on the count have a mixing problem on one
    # mode; chains flagging different dims are in different modes, which makes
    # the pooled z_prob meaningless.
    if args.chains > 1:
        # k tracks the expected flag count, but capped: if the denoiser flags
        # most dims, a top-k overlap is high by construction and says nothing.
        k = max(10, min(int(z_prob.sum().round()), z_chains.shape[1] // 4))
        tops = [set(torch.argsort(zc, descending=True)[:k].tolist())
                for zc in z_chains]
        print(f"chain agreement on the flagged set (top-{k} dims):")
        for i in range(len(tops)):
            for j in range(i + 1, len(tops)):
                inter = len(tops[i] & tops[j])
                jac = inter / len(tops[i] | tops[j])
                r = float(torch.corrcoef(
                    torch.stack([z_chains[i], z_chains[j]]))[0, 1])
                print(f"  chain {i} vs {j}: Jaccard {jac:.2f} "
                      f"({inter}/{k} shared), z_prob corr {r:.3f}")
        print(f"  dims with P>0.5 per chain: "
              f"{[int((zc > 0.5).sum()) for zc in z_chains]}", flush=True)

    # --- 4. robust posterior ---
    torch.manual_seed(3)
    m_keep = min(300, s_samples.shape[0])
    sel = torch.randperm(s_samples.shape[0])[:m_keep]
    per_s = max(1, 2000 // m_keep)
    post_rob = []
    def to_full(s_red):
        full = y_s.clone()                 # duplicated dims follow their twin
        full[keep_flat] = s_red * s_sd + s_mean
        full = full.reshape(n_ev, SUMMARY_CHANNELS)
        for event, channel in torch.nonzero(duplicate_of >= 0).tolist():
            full[event, channel] = full[event, duplicate_of[event, channel]]
        return full.reshape(1, n_ev, SUMMARY_CHANNELS)

    for i in sel:
        post_rob.append(model.sample(per_s, None, to_full(s_samples[i])))
    post_rob = torch.cat(post_rob)
    post_nonrob = model.sample(2000, None, y_s.reshape(1, n_ev, SUMMARY_CHANNELS))
    print(f"robust posterior: {post_rob.shape[0]} draws")

    # --- outputs ---
    ev_names = [e.name for e in events if e.flag == "Train"]
    zp_full = torch.zeros(n_ev * SUMMARY_CHANNELS)
    zp_full[keep_flat] = z_prob
    zp = zp_full.reshape(n_ev, SUMMARY_CHANNELS)
    order = torch.argsort(zp.max(1).values, descending=True)

    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for k, ax in enumerate(axes.ravel()):
        ax.hist(post_nonrob[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="non-robust")
        ax.hist(post_rob[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="RNPE")
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("RNPE vs non-robust posterior (summary conditioning)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"rnpe_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(np.arange(n_ev) - 0.2, zp[:, 0].numpy(), 0.4, label="total flagged")
    ax.bar(np.arange(n_ev) + 0.2, zp[:, 1].numpy(), 0.4, label="top-poly flagged" if SUMMARY_CHANNELS == 2 else "mean-poly flagged")
    if SUMMARY_CHANNELS == 3:
        ax.bar(np.arange(n_ev) + 0.6, zp[:, 2].numpy(), 0.4, label="top-poly flagged")
    ax.set_xlabel("train event index"); ax.set_ylabel("P(contaminated)")
    ax.legend(); ax.set_title("Denoiser contamination probabilities")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"rnpe_{args.name}_zprob.png", dpi=140)
    plt.close(fig)

    # posterior predictive (full simulator, both posteriors). Seed via
    # simulate(): a bare torch.manual_seed does not reset the GRF samplers'
    # own RNG buffers, so it does not make this reproducible.
    pred_rob = sim.simulate(post_rob[:args.n_pred], subset="All", seed=11)
    pred_non = sim.simulate(post_nonrob[:args.n_pred], subset="All", seed=12)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    pred_plot(axes[0, 0], log_total.numpy(), pred_rob["total"].numpy(),
              train_ev.numpy(), "RNPE -- TOTAL")
    pred_plot(axes[0, 1], log_poly.numpy(), pred_rob["poly"].numpy(),
              train_poly.numpy(), "RNPE -- SUBNATIONAL")
    pred_plot(axes[1, 0], log_total.numpy(), pred_non["total"].numpy(),
              train_ev.numpy(), "non-robust -- TOTAL")
    pred_plot(axes[1, 1], log_poly.numpy(), pred_non["poly"].numpy(),
              train_poly.numpy(), "non-robust -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"rnpe_{args.name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"rnpe_{args.name}_metrics.txt", "w") as fh:
        n_it = args.draws if args.sampler == "hmc" else args.iters
        fh.write(f"bank {n_bank}; {args.sampler} {args.chains} chains x "
                 f"{n_it}; summaries {int(keep_flat.sum())} of {SUMMARY_CHANNELS*n_ev} dims "
                 f"({int(dup.sum())} duplicates dropped), dequantised "
                 f"(seed {args.deq_seed})\n")
        if s_chains.shape[0] > 1:
            fh.write(f"convergence: R-hat max {float(rh.max()):.3f}, "
                     f"ESS min {float(es.min()):.0f}\n")
        fh.write("\n")
        fh.write("posterior means (RNPE vs non-robust):\n")
        for k, pn in enumerate(PARAM_NAMES):
            fh.write(f"  {pn:22s} rnpe {post_rob[:, k].mean():+.3f} "
                     f"(sd {post_rob[:, k].std():.3f})   "
                     f"nonrob {post_nonrob[:, k].mean():+.3f} "
                     f"(sd {post_nonrob[:, k].std():.3f})\n")
        fh.write("\ntop flagged event summaries (P(contaminated)):\n")
        for i in order[:20]:
            fh.write(f"  {ev_names[i]:26s} total {zp[i,0]:.2f}  top-poly {zp[i,1]:.2f}\n")
        fh.write("\n== RNPE predictive ==\n")
        metrics_block(log_total.numpy(), pred_rob["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred_rob["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred_rob["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred_rob["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)
        fh.write("\n== non-robust predictive ==\n")
        metrics_block(log_total.numpy(), pred_non["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred_non["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)

    pd.DataFrame({"tensor": post_rob.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"rnpe_{args.name}_posterior.parquet")
    pd.DataFrame({"tensor": pred_rob["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"rnpe_{args.name}_predictive_poly.parquet")
    print("done:", args.name)


if __name__ == "__main__":
    main()
