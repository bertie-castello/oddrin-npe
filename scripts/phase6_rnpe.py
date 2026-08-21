"""Phase 6 (1) -- RNPE re-run, with the three recorded defects fixed.

The published `rnpe (pCN)` row is known-invalid (PHASE_LOG, "BUG (2026-08-10)").
Three separate defects, each fixed here and each with its own check:

  (a) DEGENERATE SUMMARIES. `build_summaries` emitted [log total, log largest
      polygon] per event, and for the 67 of 113 train events whose single
      polygon covers the event those two are identical by construction -- 30%
      of the 226 dims were exact duplicates, so p(s) was supported on a
      lower-dimensional subspace and the spike-and-slab denoiser had no
      well-defined target. Replaced by `rnpe.rich_summaries` (7 channels,
      including the two contamination-sensitive weighted means) plus
      `rnpe.degeneracy_mask`, which drops any channel that is a deterministic
      FUNCTION of one already kept -- catching nested polygons and coarsenings
      that an equality test misses.
      CHECK: no surviving pair is functionally dependent (asserted).

  (b) DIVERGENT DENSITY OBJECTIVE. The summaries are log(count + 10) of integer
      counts with a large atom at zero, and a continuous density fitted to an
      atom is unbounded above. Fixed by dequantising the COUNTS before building
      any summary, bank and observation alike.
      CHECK: `rnpe.atom_mass` -- no dimension may put more than 1% of its mass
      on a single value (asserted). And note the PHASE_LOG rule for reading the
      ladder: a NEGATIVE -log p is not itself pathological (a dequantised zero
      count spans log 11 - log 10 = 0.095, so its density is legitimately ~10);
      the diagnostic is bounded-vs-unbounded, i.e. does the ladder plateau.

  (c) STARVED BUDGET. Held-out -log p(s) went -127.6 -> -160.2 -> -205.7 at
      30,720 -> 61,440 -> 245,760 and was still improving, so the published row
      was fitted with a density estimate a long way from converged. Re-run at
      245,760.
      CHECK: `--ladder` reports the same curve for these summaries.

  (d) THE DENOISER NEVER CONVERGED. Found after the first corrected run: three
      pCN chains each froze on a different set of ~40 flagged dims (top-45
      Jaccard 0.27 against a chance level of 0.066; pooled P>0.5 was 31 while
      the per-chain counts were 40/39/43, so pooling DESTROYED flags -- chains
      in different modes, not chains sampling one posterior). The cause is
      structural, not a budget: pCN perturbs all D coordinates at once and must
      not break the dims sitting inside a spike of sd 0.05, which forces
      beta <~ 0.05*sqrt(2/D_spike) ~ 0.004 and an autocorrelation time ~1/beta^2
      ~ 2e4 -- so 50,000 iterations bought an ESS of order 1. Fixed by three
      changes in npe_oddrin/rnpe.py: z marginalised analytically, HMC in the
      flow's base space with diagonal mass adaptation, and mode-jump moves in
      summary space for the spike/slab barrier gradients cannot cross.
      CHECK: `scripts/phase6_hmc_check.py` -- the sampler is compared against
      exact quadrature on a tractable version of the same target, and this run
      reports R-hat and ESS rather than set overlap.

Deliverables: a valid `rnpe6` row (through `_phase5.finalize`, so it joins the
comparison automatically) and `phase6_rnpe6_zprob.csv` -- the per-dimension
posterior probability that an observed summary is incompatible with the
simulator, next to an independent per-dimension bank quantile for the same
dimension. `scripts/phase6_crosscheck.py` then compares both against Phase 1's
OOD diagnosis.

Stages are cached independently: 1 and 2 need the bank (run on the pod), 3 and
4 need only cache/*.pt (run anywhere).

    python scripts/phase6_rnpe.py --ladder 30720,61440,245760   # budget check
    python scripts/phase6_rnpe.py                               # full run
"""
import argparse
import json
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
from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.rnpe import (RICH_CHANNEL_NAMES, MarginalFlow,
                             SpikeSlabDenoiser, atom_mass, degeneracy_mask,
                             deq_signal, ess, rich_summaries, split_rhat,
                             train_marginal_flow)
from npe_oddrin.summaries import POLY_FEATURE_NAMES, all_polygon_features

C = len(RICH_CHANNEL_NAMES)


def summary_inputs(events, sim):
    """Column selectors + polygon covariates for the train-event summaries.

    Empty polygons are excluded from every polygon-derived channel: they can
    never produce a simulated death, and no empty polygon carries a nonzero
    observation (verified: 0 of 147), so they contribute nothing but
    dequantisation noise and a meaningless (structurally zero) covariate row.
    """
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev[sim.poly_event_index("All")]
    poly_empty = sim.poly_empty_mask("Train")
    ev_tr = sim.poly_event_index("Train")[~poly_empty]
    feats_all = all_polygon_features(events, "Train")
    cols = [POLY_FEATURE_NAMES.index("max_mmi"),
            POLY_FEATURE_NAMES.index("log_pop_total")]
    return (train_ev, poly_is_train, ~poly_empty, ev_tr,
            feats_all[~poly_empty][:, cols].contiguous())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rnpe6")
    # Outputs are keyed by --name, trained networks by --cache-name. They are
    # separate so a run that changes only the DENOISER -- the pCN control, a
    # different rho0, a sampler comparison -- reuses the summary NPE and the
    # marginal flow instead of spending an hour retraining two networks that
    # the change does not affect.
    ap.add_argument("--cache-name", default=None,
                    help="checkpoint key for the summary NPE and marginal flow "
                         "(default: --name)")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--flow-epochs", type=int, default=150)
    # 16, not 3: chains are pushed through the flow as ONE batch, so they are
    # nearly free -- measured on the check problem, 4 -> 32 chains cost 139s ->
    # 185s for 8x the draws. Buy ESS with chains before buying it with draws.
    ap.add_argument("--chains", type=int, default=16)
    # DEFAULT CHANGED to HMC. Running pCN longer was the wrong fix: at 361 dims
    # its step size adapts to beta ~ 0.007, because a global isotropic proposal
    # perturbs every coordinate at once and must not break the ~330 dims sitting
    # inside a spike of sd 0.05 -- beta <~ 0.05 * sqrt(2/330) ~ 0.004 is what
    # 25% acceptance costs, which is what was observed. Autocorrelation time
    # ~1/beta^2 ~ 2e4, so 50,000 iterations bought an ESS of order 1 and three
    # chains each froze on a different set of ~40 flagged dims (Jaccard 0.27
    # against a chance level of 0.066; pooled P>0.5 was 31 while the per-chain
    # counts were 40/39/43, i.e. pooling DESTROYED flags -- the signature of
    # chains in different modes). pCN is dimension-robust with respect to the
    # PRIOR, not to a likelihood that is sharp in essentially every direction.
    #
    # Three changes fix it: z is marginalised analytically; the sampler becomes
    # gradient-based HMC in the flow's base space with an adapted diagonal mass
    # matrix; and mode-jump Metropolis moves cross the spike/slab barrier that
    # marginalising z smooths but does not remove. `--sampler pcn` is kept so
    # the comparison can be reproduced rather than asserted.
    ap.add_argument("--sampler", choices=("hmc", "pcn"), default="hmc")
    ap.add_argument("--draws", type=int, default=2000,
                    help="HMC: post-warmup draws per chain")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--leapfrog", type=int, default=24,
                    help="HMC: max leapfrog steps (jittered each iteration)")
    # The knob to turn if R-hat comes back marginal: it sets how often each
    # summary dim is offered a spike<->slab jump, i.e. the mode-SWITCHING rate,
    # which is what a residual between-chain gap measures. On the check problem
    # 12 -> 24 moved R-hat_max 1.0123 -> 1.0058 for ~25% more wall time; raising
    # --draws instead buys ESS but not the between-chain term. Blocks stay at 2
    # on purpose (acceptance decays fast with block size).
    ap.add_argument("--n-flip", type=int, default=24,
                    help="HMC: mode-jump sweeps per iteration")
    ap.add_argument("--hmc-device", default=None,
                    help="HMC: torch device; default = wherever the flow sits")
    ap.add_argument("--iters", type=int, default=100000,
                    help="pCN only")
    ap.add_argument("--burn", type=int, default=40000, help="pCN only")
    ap.add_argument("--rho0", type=float, default=0.1)
    ap.add_argument("--probe", type=int, default=20000,
                    help="bank sims used by the degeneracy filter")
    ap.add_argument("--deq-seed", type=int, default=11)
    ap.add_argument("--obs-seed", type=int, default=0)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--ladder", default=None,
                    help="comma-separated bank sizes: train ONLY the marginal "
                         "flow at each and report held-out -log p(s). Exits.")
    ap.add_argument("--stability", action="store_true",
                    help="re-denoise with a second observation dequantisation "
                         "draw and report overlap of the flagged set")
    args = ap.parse_args()
    cache_name = args.cache_name or args.name

    s = Setup(variant="base", load_bank=False)
    events, sim = s.events, s.sim
    train_ev, poly_is_train, keep_poly, ev_tr, poly_feat = summary_inputs(
        events, sim)
    E = int(train_ev.sum())

    bank = simbank.load(args.max_sims)
    n_bank = bank["theta"].shape[0]
    poly_bank = bank["poly"][:, poly_is_train][:, keep_poly].contiguous()
    total_bank = bank["total"][:, train_ev].contiguous()
    print(f"bank: {n_bank} sims; {E} train events, "
          f"{int(keep_poly.sum())} non-empty train polygons", flush=True)

    def build(pl, tl, seed):
        return rich_summaries(pl, tl, ev_tr, E, poly_feat, deq_seed=seed)

    # --- summaries + degeneracy filter --------------------------------------
    n_probe = min(n_bank, args.probe)
    s_raw_p = build(poly_bank[:n_probe], total_bank[:n_probe], None)
    s_deq_p = build(poly_bank[:n_probe], total_bank[:n_probe], args.deq_seed)
    keep, dropped = degeneracy_mask(s_raw_p, s_deq_p)
    keep_flat = keep.reshape(-1)
    D = int(keep_flat.sum())
    print(f"summaries: {E} events x {C} channels = {E*C} dims -> {D} kept "
          f"({len(dropped)} dropped)", flush=True)
    by_reason = pd.Series([r for _, _, r in dropped]).value_counts()
    for reason, k in by_reason.items():
        print(f"    dropped {k:4d}: {reason}")
    for c, nm in enumerate(RICH_CHANNEL_NAMES):
        print(f"    channel {nm:11s} kept {int(keep[:, c].sum()):3d} / {E}")

    # CHECK (a): nothing functionally dependent survives.
    from npe_oddrin.rnpe import _determined_by
    bad = []
    for e in range(E):
        ch = [c for c in range(C) if keep[e, c]]
        for i, ci in enumerate(ch):
            for cj in ch[i + 1:]:
                a = s_raw_p[:, e, ci].numpy()
                b = s_raw_p[:, e, cj].numpy()
                if _determined_by(a, b) or _determined_by(b, a):
                    bad.append((e, ci, cj))
    assert not bad, f"{len(bad)} surviving functionally-dependent pairs: {bad[:5]}"
    print(f"check (a) OK: no functional dependence among the {D} kept dims "
          f"over {n_probe} sims", flush=True)

    s_deq = build(poly_bank, total_bank, args.deq_seed)
    s_flat = s_deq.reshape(n_bank, -1)[:, keep_flat]

    # CHECK (b): dequantisation left no atoms. Before the fix the median
    # dimension put 42% of its mass on one value.
    am = atom_mass(s_deq[:n_probe], keep_flat)
    print(f"check (b) atom mass: max {am.max():.5f}, median {am.median():.5f} "
          f"(pre-fix median was 0.42)", flush=True)
    assert am.max() < 0.01, f"dimension with {am.max():.3f} mass on one value"

    # Diagnostic (not a filter): which dims are carried by counts and which by
    # the dequantisation noise. A noise-carried dim is one the simulator says
    # is always zero -- exactly where a contaminated observation shows up.
    sig = deq_signal(build(poly_bank[:n_probe], total_bank[:n_probe], 101),
                     build(poly_bank[:n_probe], total_bank[:n_probe], 202))
    sig = sig[keep_flat]
    print(f"    dequantisation signal (corr of two draws): median "
          f"{sig.median():.3f}, {int((sig < 0.1).sum())} dims below 0.1 "
          f"(kept deliberately)", flush=True)

    s_mean, s_sd = s_flat.mean(0), s_flat.std(0).clamp_min(1e-6)

    # --- budget ladder -------------------------------------------------------
    if args.ladder:
        print("\nMarginal-flow budget ladder (held-out -log p(s); lower is a "
              "better density estimate).\nRead it as bounded-vs-unbounded: a "
              "curve that plateaus is converged, one that keeps\nfalling is "
              "diverging (the pre-fix failure) or starved.\n")
        rows = []
        for n in [int(v) for v in args.ladder.split(",")]:
            if n > n_bank:
                print(f"  {n:>7d}: skipped (bank has {n_bank})")
                continue
            flow = MarginalFlow(dim=D)
            hist = []
            t0 = time.time()
            best = train_marginal_flow(flow, (s_flat[:n] - s_mean) / s_sd,
                                       epochs=args.flow_epochs, patience=12,
                                       verbose=False, hist_out=hist)
            rows.append((n, best, len(hist), (time.time() - t0) / 60))
            print(f"  {n:>7d} sims: val {best:9.3f} after {len(hist)} epochs "
                  f"({rows[-1][3]:.1f} min)", flush=True)
        with open(OUTPUT_DIR / f"phase6_{args.name}_ladder.txt", "w") as fh:
            fh.write(f"marginal-flow budget ladder, {D} summary dims\n")
            fh.write("held-out -log p(s), lower better\n\n")
            for n, b, ep, t in rows:
                fh.write(f"  {n:>7d} sims: {b:9.3f}  ({ep} epochs, {t:.1f} min)\n")
            if len(rows) > 1:
                fh.write(f"\nlast step improved val by "
                         f"{rows[-2][1] - rows[-1][1]:.3f} nats\n")
        print(f"wrote phase6_{args.name}_ladder.txt")
        return

    # --- 1. summary-conditioned NPE -----------------------------------------
    npe_name = f"npe_{cache_name}_summary"
    if (CACHE_DIR / f"{npe_name}.pt").exists():
        model = load_model(events, npe_name)
        print("loaded cached summary NPE")
    else:
        model = NPEModel(events, subset="Train", use_poly=False,
                         event_channels=C, dim=s.dim, transform=s.transform)
        t0 = time.time()
        hist = train_npe(model, bank["theta"], None,
                         s_deq * keep.view(1, E, C),
                         max_epochs=args.epochs, patience=args.patience)
        print(f"summary NPE trained in {(time.time()-t0)/60:.1f} min, "
              f"best val {hist['best_val']:.4f}")
        save_model(model, npe_name, meta={"n_sims": n_bank, "n_dims": D})

    # --- 2. marginal flow ----------------------------------------------------
    mf_path = CACHE_DIR / f"marginal_flow_{cache_name}.pt"
    flow = MarginalFlow(dim=D)
    flow_val = float("nan")
    if mf_path.exists():
        ck = torch.load(mf_path, weights_only=True)
        cached_dim = ck.get("dim")
        if cached_dim != D:
            raise RuntimeError(
                f"incompatible marginal-flow cache {mf_path}: checkpoint "
                f"has dim={cached_dim}, but this run requires dim={D}. "
                "Use a different --name or remove the stale checkpoint."
            )
        flow.load_state_dict(ck["state"])
        flow_val = ck.get("val", float("nan"))
        flow.eval()
        print(f"loaded cached marginal flow (val {flow_val:.3f})")
    else:
        t0 = time.time()
        flow_hist = []
        flow_val = train_marginal_flow(flow, (s_flat - s_mean) / s_sd,
                                       epochs=args.flow_epochs, patience=12,
                                       hist_out=flow_hist)
        print(f"marginal flow trained in {(time.time()-t0)/60:.1f} min, "
              f"val {flow_val:.3f} after {len(flow_hist)} epochs")
        torch.save({"state": flow.state_dict(), "val": flow_val,
                    "n_sims": n_bank, "dim": D,
                    "history": flow_hist}, mf_path)

    # --- 3. denoise the real observation ------------------------------------
    y_poly = s.log_poly[s.train_poly][None, :][:, keep_poly].contiguous()
    y_tot = s.log_total[train_ev][None, :].contiguous()

    def denoise(obs_seed, chains, tag=""):
        y_s = build(y_poly, y_tot, obs_seed)[0]                  # (E, C)
        y_red = y_s.reshape(-1)[keep_flat]
        y_std = (y_red - s_mean) / s_sd
        den = SpikeSlabDenoiser(flow, y_std, rho0=args.rho0)
        if args.sampler == "hmc":
            t0 = time.time()
            out = den.run_hmc(n_draws=args.draws, warmup=args.warmup,
                              chains=chains, n_leapfrog=args.leapfrog,
                              n_flip=args.n_flip, seed=100,
                              device=args.hmc_device, verbose=not tag)
            s_ch, zp = out["s_chains"], out["z_prob_chains"]
            out["minutes"] = (time.time() - t0) / 60
            fl = zp.sum(1)
            print(f"  {tag}{chains} chains x {s_ch.shape[1]} draws in "
                  f"{out['minutes']:.1f} min; expected flags per chain "
                  f"{fl.min():.1f}-{fl.max():.1f} (mean {fl.mean():.1f})",
                  flush=True)
            print(f"  {tag}HMC accept {out['accept'].mean():.2f}, "
                  f"step {out['step'].mean():.4f}, "
                  f"flip accept {out['flip_accept']:.3f} "
                  f"(block {out['flip_block']}), "
                  f"divergences {int(out['divergences'].sum())}", flush=True)
        else:
            all_s, per_chain = [], []
            for c in range(chains):
                o = den.run_pcn(n_iter=args.iters, burn=args.burn, thin=10,
                                seed=100 + c, verbose=(c == 0 and not tag))
                all_s.append(o["s"])
                per_chain.append(o["z_prob"])
                print(f"  {tag}chain {c}: {o['s'].shape[0]} samples, "
                      f"expected flags {o['z_prob'].sum():.1f}", flush=True)
            s_ch = torch.stack(all_s)                        # (chains, n, D)
            zp = torch.stack(per_chain)
            out = None
        return s_ch, zp, y_s, y_std, out

    s_chains, z_chains, y_s, y_std, hmc_out = denoise(args.obs_seed,
                                                      args.chains)
    s_samples = s_chains.reshape(-1, s_chains.shape[-1])
    z_prob = z_chains.mean(0)

    # --- convergence: R-hat and ESS on continuous functionals ----------------
    # This replaces "do the flagged SETS overlap" as the primary diagnostic.
    # Set overlap cannot separate "the chains disagree" from "the posterior is
    # genuinely ambiguous", because ranking near-tied probabilities is unstable
    # either way; R-hat and ESS on the log-likelihood and on the summary
    # coordinates are the statistics a reader can argue with. Gate on ESS.
    diag = {}
    if s_chains.shape[0] > 1:
        rhat_s = split_rhat(s_chains)                        # (D,)
        ess_s = ess(s_chains)                                # (D,)
        diag = {"rhat_s_max": float(rhat_s.max()),
                "rhat_s_med": float(rhat_s.median()),
                "ess_s_min": float(ess_s.min()),
                "ess_s_med": float(ess_s.median()),
                "n_rhat_above_1p01": int((rhat_s > 1.01).sum()),
                "n_ess_below_400": int((ess_s < 400).sum())}
        print(f"\nconvergence over {s_chains.shape[0]} chains x "
              f"{s_chains.shape[1]} draws:")
        print(f"  s coords: R-hat max {diag['rhat_s_max']:.3f}, "
              f"median {diag['rhat_s_med']:.3f}; "
              f"{diag['n_rhat_above_1p01']}/{D} above 1.01")
        print(f"  s coords: ESS min {diag['ess_s_min']:.0f}, "
              f"median {diag['ess_s_med']:.0f}; "
              f"{diag['n_ess_below_400']}/{D} below 400")
        if hmc_out is not None:
            diag["rhat_loglik"] = float(split_rhat(hmc_out["loglik"]))
            diag["ess_loglik"] = float(ess(hmc_out["loglik"]))
            diag["divergences"] = int(hmc_out["divergences"].sum())
            print(f"  log-lik : R-hat {diag['rhat_loglik']:.3f}, "
                  f"ESS {diag['ess_loglik']:.0f}")
            print(f"  divergences: {diag['divergences']}", flush=True)
        ok = (diag["rhat_s_max"] < 1.01 and diag["ess_s_min"] > 400
              and diag.get("divergences", 0) == 0)
        print(f"  VERDICT: {'converged' if ok else 'NOT CONVERGED'} "
              f"(want R-hat < 1.01, ESS > 400, 0 divergences)", flush=True)
        diag["converged"] = bool(ok)

    # --- do the chains agree on WHICH dims, not just how many? ---------------
    # Retained as a secondary, interpretable check. Chance-level Jaccard for two
    # random k-subsets of D dims is k/(2D - k), so read the numbers against that
    # rather than against 1.
    if z_chains.shape[0] > 1:
        # k tracks the expected flag count, but capped: if the denoiser flags
        # most dims, a top-k overlap is high by construction and says nothing.
        k = max(10, min(int(z_chains.mean(0).sum().round()),
                        z_chains.shape[1] // 4))
        tops = [set(torch.argsort(zc, descending=True)[:k].tolist())
                for zc in z_chains]
        chance = k / (2 * z_chains.shape[1] - k)
        print(f"\nchain agreement on the flagged set (top-{k} dims; "
              f"chance level {chance:.3f}):")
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

    stability = None
    if args.stability:
        # The observation is dequantised too, so its summaries carry a U(0,1)
        # draw. If the flagged set moved with that draw, the flags would be an
        # artefact of the dequantisation rather than of the data.
        # half the chains: this is a comparison of flag RANKINGS between two
        # dequantisation draws, which does not need the main run's precision.
        _, z2_ch, _, _, _ = denoise(args.obs_seed + 1, max(2, args.chains // 2),
                                    tag="stability ")
        z2 = z2_ch.mean(0)
        k = 20
        a = set(torch.argsort(z_prob, descending=True)[:k].tolist())
        b = set(torch.argsort(z2, descending=True)[:k].tolist())
        stability = len(a & b) / len(a | b)
        print(f"stability: top-{k} flagged Jaccard across observation "
              f"dequantisation draws = {stability:.2f}", flush=True)

    # --- 4. robust posterior -------------------------------------------------
    def to_full(s_red_std):
        full = torch.zeros(E * C)
        full[keep_flat] = s_red_std * s_sd + s_mean
        return full.reshape(1, E, C)

    torch.manual_seed(3)
    m_keep = min(300, s_samples.shape[0])
    sel = torch.randperm(s_samples.shape[0])[:m_keep]
    per_s = max(1, args.post_samples // m_keep)
    post_rob = torch.cat([model.sample(per_s, None, to_full(s_samples[i]))
                          for i in sel])
    post_non = model.sample(args.post_samples, None, to_full(y_std))
    print(f"robust posterior: {post_rob.shape[0]} draws", flush=True)

    # --- z_prob map + independent per-dim bank quantile ----------------------
    ev_names = [e.name for e in events if e.flag == "Train"]
    yq = y_s.reshape(-1)[keep_flat]
    q_lo = (s_flat < yq[None, :]).float().mean(0)
    q_hi = (s_flat <= yq[None, :]).float().mean(0)
    idx = torch.where(keep_flat)[0]
    rows = pd.DataFrame({
        "dim": np.arange(D),
        "event": [ev_names[int(i) // C] for i in idx],
        "channel": [RICH_CHANNEL_NAMES[int(i) % C] for i in idx],
        "z_prob": z_prob.numpy(),
        "y": yq.numpy(),
        "y_std": y_std.numpy(),
        "bank_q_lo": q_lo.numpy(),
        "bank_q_hi": q_hi.numpy(),
        "deq_signal": sig.numpy(),
        "s_post_mean": (s_samples.mean(0) * s_sd + s_mean).numpy(),
    })
    rows["ood_high"] = rows.bank_q_lo > 0.995
    rows["ood_low"] = rows.bank_q_hi < 0.005
    rows.sort_values("z_prob", ascending=False).to_csv(
        OUTPUT_DIR / f"phase6_{args.name}_zprob.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    zz = torch.zeros(E * C)
    zz[keep_flat] = z_prob
    zz = zz.reshape(E, C)
    im = axes[0].imshow(zz.numpy().T, aspect="auto", cmap="magma",
                        vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_yticks(range(C))
    axes[0].set_yticklabels(RICH_CHANNEL_NAMES, fontsize=8)
    axes[0].set_xlabel("train event index")
    axes[0].set_title("P(summary incompatible with the simulator)")
    plt.colorbar(im, ax=axes[0])
    axes[1].scatter(rows.bank_q_lo, rows.z_prob, s=14, alpha=0.6)
    axes[1].set_xlabel("bank quantile of the observation (independent)")
    axes[1].set_ylabel("denoiser P(contaminated)")
    axes[1].set_title("spike-and-slab flags vs marginal OOD quantile")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase6_{args.name}_zprob.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for k, ax in enumerate(axes.ravel()):
        ax.hist(post_non[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="non-robust")
        ax.hist(post_rob[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="RNPE")
        ax.set_title(s.param_names[k], fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{args.name}: RNPE vs non-robust (same summary NPE)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase6_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    top = rows.sort_values("z_prob", ascending=False).head(20)
    extra = [
        f"bank                              {n_bank} sims",
        f"summary dims                      {D} of {E*C} "
        f"({len(dropped)} dropped by the degeneracy filter)",
        f"marginal flow held-out -log p(s)  {flow_val:.3f}",
        f"max atom mass (check b)           {am.max():.5f}",
        f"denoising                         {args.chains} chains x "
        + (f"{args.draws} HMC draws (+{args.warmup} warmup), z marginalised"
           if args.sampler == "hmc" else f"{args.iters} pCN iters")
        + f", rho0 {args.rho0}",
        f"expected flagged dims             {float(z_prob.sum()):.1f} of {D}",
        f"dims with P(contaminated) > 0.5   {int((z_prob > 0.5).sum())}",
    ]
    if diag:
        extra += [
            (f"R-hat over s (max / median)       {diag['rhat_s_max']:.3f} / "
             f"{diag['rhat_s_med']:.3f}"),
            (f"ESS over s (min / median)         {diag['ess_s_min']:.0f} / "
             f"{diag['ess_s_med']:.0f}"),
            (f"dims with R-hat > 1.01            {diag['n_rhat_above_1p01']} "
             f"of {D}"),
        ]
        if "rhat_loglik" in diag:
            extra.append(f"log-lik R-hat / ESS               "
                         f"{diag['rhat_loglik']:.3f} / "
                         f"{diag['ess_loglik']:.0f}")
            extra.append(f"divergences                       "
                         f"{diag['divergences']}")
            extra.append(f"HMC / mode-jump acceptance        "
                         f"{hmc_out['accept'].mean():.2f} / "
                         f"{hmc_out['flip_accept']:.3f}")
        extra.append(f"convergence verdict               "
                     f"{'converged' if diag['converged'] else 'NOT CONVERGED'}")
    if stability is not None:
        extra.append(f"flag stability (Jaccard, top 20)  {stability:.2f}")
    extra.append("")
    extra.append("most-flagged summary dimensions:")
    for _, r in top.iterrows():
        extra.append(f"  {r.event:24s} {r.channel:11s} P={r.z_prob:.2f}  "
                     f"bank q_lo={r.bank_q_lo:.4f}  y={r.y:+.3f}")

    m = finalize(args.name, post_rob, s, phase="6",
                 header=(f"RNPE (Ward et al. 2022), Phase 6 re-run with the "
                         f"degenerate-summary, dequantisation and budget "
                         f"defects fixed.\nConditions on {D} per-event summary "
                         f"dims, not the full polygon vector."),
                 extra_lines=extra, n_pred=args.n_pred)

    pd.DataFrame({"tensor": post_non.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase6_{args.name}_nonrobust_posterior.parquet")
    (OUTPUT_DIR / f"phase6_{args.name}_meta.json").write_text(json.dumps({
        "n_sims": n_bank, "n_dims": D, "n_dropped": len(dropped),
        "flow_val": flow_val, "atom_max": float(am.max()),
        "expected_flags": float(z_prob.sum()), "stability": stability,
        "sampler": args.sampler, "chains": args.chains,
        **diag,
        **{k: float(v) for k, v in m.items()}}, indent=2))
    print(f"wrote phase6_{args.name}_zprob.csv and the finalize artefacts")


if __name__ == "__main__":
    main()
