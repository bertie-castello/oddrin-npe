"""Phase 4 -- Robust NPE for the multivariate model (Ward et al. 2022).

SBC established that the flow learns rho, tau, mu_bd and sigma_bd correctly on
well-specified data, so their railing on the real observation is
misspecification. RNPE is the tool for that: it puts a spike-and-slab error
model between the observation and the conditioning summaries, so dimensions the
simulator cannot reproduce get down-weighted rather than dragging the
posterior -- and, crucially for this project, WITHOUT dropping buildDam.

Summaries, per train event and impact type:
    [log(total+10) x 3, log(top polygon+10) x 3]   -> (E, 6)
zeroed where unusable (no observed total, or buildDam on an event with no
building-exposure layer). The marginal flow p(s) is fitted over the usable
dimensions only -- feeding it structurally-constant columns wastes capacity and
gives the denoiser nothing to flag.

Pipeline (each stage cached, so it can be split across machines):
  1. summary-conditioned NPE q(theta | s)      needs the bank -> run on the pod
  2. marginal flow p(s)                        needs the bank -> run on the pod
  3. pCN spike-and-slab denoising of y         cache only     -> run anywhere
  4. robust posterior E_{s|y} q(theta | s), predictive, metrics

So: run once on the pod (trains + caches 1 and 2), pull cache/*.pt, re-run
locally to get 3 and 4. Re-running with the caches present skips straight to
the denoising.

    # on the pod (bank lives there)
    python scripts/phase4_rnpe.py --name rnpe_multi
    # budget question: is the marginal flow starved at 61k?
    python scripts/phase4_rnpe.py --ladder 30720,61440,245760

    # locally, after pulling cache/npe_rnpe_multi_summary.pt + marginal_flow_*
    python scripts/phase4_rnpe.py --name rnpe_multi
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

from _common import metrics_block
from npe_oddrin import simbank
from npe_oddrin.config import (CACHE_DIR, MULTI_PARAM_NAMES,
                               MULTI_T_PARAM_NAMES, MULTI_T_UNIFORM_BOUNDS,
                               MULTI_UNIFORM_BOUNDS, N_PARAMS_MULTI_T,
                               OUTPUT_DIR)
from npe_oddrin.data import (IMPACT_TYPES, load_events_cached,
                             load_multi_impacts_cached, multi_event_totals,
                             multi_observed_vectors)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.multisim import MultiImpactSimulator, MultiStudentTSimulator
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.rnpe import (MarginalFlow, SpikeSlabDenoiser, dequantise,
                             train_marginal_flow)

K = len(IMPACT_TYPES)
N_CH = 2 * K          # 3 totals + 3 top-polygons per event


def build_multi_summaries(poly_x, event_x, poly_slot, n_slot):
    """poly_x (N, P_usable), event_x (N, E, 3) -> (N, E, 6).

    Channels 0-2 are the per-impact event totals, 3-5 the per-impact
    top-polygon values (the largest single observation of that impact in that
    event -- the dimension a reporting discrepancy shows up in first)."""
    N, E = event_x.shape[0], event_x.shape[1]
    top = torch.full((N, n_slot), -1e9)
    if poly_x.shape[1]:
        idx = poly_slot[None, :].expand(N, -1)
        top.scatter_reduce_(1, idx, poly_x, reduce="amax", include_self=True)
    top = top.view(N, E, K).clamp_min(0.0)      # empty slots -> 0, matching the mask
    return torch.cat([event_x, top], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rnpe_multi")
    ap.add_argument("--bank-dir", default=None)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--chains", type=int, default=3)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--burn", type=int, default=3000)
    ap.add_argument("--rho0", type=float, default=0.1)
    ap.add_argument("--ladder", default=None,
                    help="comma-separated bank sizes: train ONLY the marginal "
                         "flow at each and report held-out log-likelihood, to "
                         "test whether the denoiser's density estimate is "
                         "simulation-starved. Exits afterwards.")
    args = ap.parse_args()

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    bank_dir = args.bank_dir or (CACHE_DIR / "simbank_multi")
    bank = simbank.load(args.max_sims, bank_dir=bank_dir)
    n_bank, dim = bank["theta"].shape
    is_t = dim == N_PARAMS_MULTI_T
    names = MULTI_T_PARAM_NAMES if is_t else MULTI_PARAM_NAMES
    bounds = MULTI_T_UNIFORM_BOUNDS if is_t else MULTI_UNIFORM_BOUNDS
    SimCls = MultiStudentTSimulator if is_t else MultiImpactSimulator
    sim = SimCls(events, multi)
    print(f"bank: {n_bank} sims x {dim} params from {bank_dir}")

    # --- summary construction ------------------------------------------------
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    E = int(train_ev.sum())
    _, avail = multi_event_totals(events, multi)
    avail_tr = avail[train_ev]                                   # (E, 3)

    poly_is_train = train_ev[sim.poly_event_index("All")]
    usable_tr = sim.poly_usable_mask("Train")                    # (P_train,)
    ev_tr = sim.poly_event_index("Train")
    im_tr = sim.poly_impact_index("Train")
    slot_tr = (ev_tr * K + im_tr)[usable_tr]

    poly_bank = bank["poly"][:, poly_is_train][:, usable_tr]
    event_bank = bank["total"][:, train_ev, :] * avail_tr[None, :, :]
    probe = min(n_bank, 2000)          # enough to identify exact duplication
    s_bank = build_multi_summaries(poly_bank, event_bank, slot_tr, E * K)

    # Which of the E*6 dims carry information at all.
    #
    # The top-polygon channel is kept ONLY where the event has >= 2 usable
    # polygons of that impact. With exactly one polygon the polygon covers the
    # event, so max-polygon == total identically -- in every simulation and in
    # the observation. That happens for 68/113 mortality, 96/103 displacement
    # and 30/36 buildDam train events, i.e. ~186 of 510 dims would be exact
    # duplicates. A duplicated coordinate makes p(s) degenerate (supported on a
    # lower-dimensional subspace), so the flow's log-density diverges and the
    # spike-and-slab denoiser has no well-defined target -- flagging one twin
    # and not the other is incoherent.
    # The structural rule (>= 2 polygons) catches most of it but not nested
    # polygons -- an event can have two polygons one of which still covers the
    # whole event, so the max equals the total anyway. Detect the duplication
    # empirically from the bank instead: identical across hundreds of
    # independent simulations means identical by construction.
    counts = torch.bincount(slot_tr, minlength=E * K)
    s_probe = build_multi_summaries(poly_bank[:probe], event_bank[:probe],
                                    slot_tr, E * K)
    is_dup = ((s_probe[:, :, :K] - s_probe[:, :, K:]).abs().max(0).values
              < 1e-6)                                        # (E, K)
    has_poly = (counts >= 2) & ~is_dup.reshape(-1)
    usable_flat = torch.cat([avail_tr.reshape(-1), has_poly]).reshape(2, E, K) \
        .permute(1, 0, 2).reshape(E, N_CH).reshape(-1)
    s_bank = s_bank * usable_flat.view(1, E, N_CH)
    # counts are integers -> the summaries are discrete with a big atom at
    # zero; dequantise before any density is fitted to them (see rnpe.py)
    s_deq = dequantise(s_bank) * usable_flat.view(1, E, N_CH)
    s_flat = s_deq.reshape(n_bank, -1)[:, usable_flat]
    D = int(usable_flat.sum())
    print(f"summaries: {E} train events x {N_CH} channels -> {D} usable dims "
          f"(of {E * N_CH})")
    for k, ty in enumerate(IMPACT_TYPES):
        print(f"    {ty:13s} totals {int(avail_tr[:, k].sum()):3d}  "
              f"top-polys {int(has_poly.view(E, K)[:, k].sum()):3d} "
              f"(events with >=2 usable polygons)")
    dup = 0
    for k in range(K):
        same = ((s_bank[:, :, k] - s_bank[:, :, K + k]).abs().max(0).values < 1e-6)
        dup += int((same & avail_tr[:, k] & has_poly.view(E, K)[:, k]).sum())
    assert dup == 0, (f"{dup} summary dims are exact duplicates of their total "
                      "-- p(s) would be degenerate")
    s_mean, s_sd = s_flat.mean(0), s_flat.std(0).clamp_min(1e-6)

    # --- budget ladder for the marginal flow only ---------------------------
    if args.ladder:
        print("\nMarginal-flow budget ladder (held-out -log p(s); lower better)")
        print("If this is still falling at the top of the ladder, the "
              "denoiser's density estimate is simulation-starved.\n")
        rows = []
        for n in [int(v) for v in args.ladder.split(",")]:
            if n > n_bank:
                print(f"  {n:>7d}: skipped (bank has {n_bank})")
                continue
            sub = (s_flat[:n] - s_mean) / s_sd
            flow = MarginalFlow(dim=D)
            t0 = time.time()
            best = train_marginal_flow(flow, sub, epochs=150, patience=12,
                                       verbose=False)
            rows.append((n, best, (time.time() - t0) / 60))
            print(f"  {n:>7d} sims: val {best:9.3f}   ({rows[-1][2]:.1f} min)",
                  flush=True)
        with open(OUTPUT_DIR / f"phase4_{args.name}_ladder.txt", "w") as fh:
            fh.write("marginal-flow budget ladder (held-out -log p(s))\n")
            for n, b, t in rows:
                fh.write(f"  {n:>7d} sims: {b:9.3f}  ({t:.1f} min)\n")
            if len(rows) > 1:
                d = rows[-2][1] - rows[-1][1]
                fh.write(f"\nlast step improved val by {d:.3f} nats\n")
        return

    # --- 1. summary-conditioned NPE -----------------------------------------
    npe_name = f"npe_{args.name}_summary"
    if (CACHE_DIR / f"{npe_name}.pt").exists():
        model = load_model(events, npe_name)
        print("loaded cached summary NPE")
    else:
        model = NPEModel(events, subset="Train", use_poly=False,
                         event_channels=N_CH, dim=dim,
                         transform=ParamTransform(dim, bounds))
        t0 = time.time()
        # dequantised, so the NPE conditions on the same scale the denoiser
        # emits samples in
        hist = train_npe(model, bank["theta"], None, s_deq,
                         max_epochs=args.epochs, patience=args.patience)
        print(f"summary NPE trained in {(time.time()-t0)/60:.1f} min, "
              f"best val {hist['best_val']:.4f}")
        save_model(model, npe_name, meta={"n_sims": n_bank})

    # --- 2. marginal flow ----------------------------------------------------
    mf_path = CACHE_DIR / f"marginal_flow_{args.name}.pt"
    flow = MarginalFlow(dim=D)
    if mf_path.exists():
        flow.load_state_dict(torch.load(mf_path, weights_only=True))
        flow.eval()
        print("loaded cached marginal flow")
    else:
        t0 = time.time()
        best = train_marginal_flow(flow, (s_flat - s_mean) / s_sd,
                                   epochs=150, patience=12)
        print(f"marginal flow trained in {(time.time()-t0)/60:.1f} min, "
              f"val {best:.3f}")
        torch.save(flow.state_dict(), mf_path)

    # --- 3. denoise the real observation ------------------------------------
    obs = multi_observed_vectors(multi)
    log_tot_obs, _ = multi_event_totals(events, multi)
    y_poly = obs["log_obs"][obs["train"]][None, :][:, usable_tr]
    y_event = log_tot_obs[train_ev][None, :, :] * avail_tr[None, :, :]
    y_s = build_multi_summaries(y_poly, y_event, slot_tr, E * K)
    y_s = y_s * usable_flat.view(1, E, N_CH)
    y_deq = dequantise(y_s, seed=0) * usable_flat.view(1, E, N_CH)
    y_red = y_deq.reshape(1, -1)[0, usable_flat]
    y_std = (y_red - s_mean) / s_sd

    all_s, zp_acc = [], torch.zeros_like(y_std)
    for c in range(args.chains):
        den = SpikeSlabDenoiser(flow, y_std, rho0=args.rho0)
        out = den.run_pcn(n_iter=args.iters, burn=args.burn, thin=10,
                          seed=100 + c, verbose=(c == 0))
        all_s.append(out["s"])
        zp_acc += out["z_prob"]
        print(f"chain {c}: {out['s'].shape[0]} samples, "
              f"mean flags {out['z_prob'].sum():.1f}")
    s_samples = torch.cat(all_s)
    z_prob = zp_acc / args.chains

    # --- 4. robust posterior -------------------------------------------------
    def to_full(s_red_std):
        """reduced standardised -> (1, E, 6) raw, for the summary NPE"""
        full = torch.zeros(E * N_CH)
        full[usable_flat] = s_red_std * s_sd + s_mean
        return full.reshape(1, E, N_CH)

    torch.manual_seed(3)
    m_keep = min(300, s_samples.shape[0])
    sel = torch.randperm(s_samples.shape[0])[:m_keep]
    per_s = max(1, 2000 // m_keep)
    post_rob = torch.cat([model.sample(per_s, None, to_full(s_samples[i]))
                          for i in sel])
    post_nonrob = model.sample(2000, None, to_full(y_std))
    print(f"robust posterior: {post_rob.shape[0]} draws")

    # --- outputs -------------------------------------------------------------
    ev_names = [e.name for e in events if e.flag == "Train"]
    zp_full = torch.zeros(E * N_CH)
    zp_full[usable_flat] = z_prob
    zp = zp_full.reshape(E, N_CH)

    nrow = 4 if dim > 16 else 3
    fig, axes = plt.subplots(nrow, 5, figsize=(17, 2.6 * nrow))
    for k, ax in enumerate(axes.ravel()):
        if k >= dim:
            ax.axis("off"); continue
        ax.hist(post_nonrob[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="non-robust")
        ax.hist(post_rob[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="RNPE")
        ax.set_title(names[k], fontsize=9)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle(f"{args.name}: RNPE vs non-robust (summary conditioning)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for k, ty in enumerate(IMPACT_TYPES):
        ax.plot(zp[:, k].numpy(), marker="o", ms=3, lw=0.8, label=f"{ty} total")
        ax.plot(zp[:, K + k].numpy(), marker="x", ms=3, lw=0.8, ls="--",
                label=f"{ty} top-poly")
    ax.set_xlabel("train event index"); ax.set_ylabel("P(contaminated)")
    ax.legend(fontsize=7, ncol=3); ax.set_title("Denoiser contamination probabilities")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{args.name}_zprob.png", dpi=140)
    plt.close(fig)

    # posterior predictive through the full multivariate simulator
    torch.manual_seed(11)
    pred = sim.simulate(post_rob[:1000], subset="All")
    pred_pol, pred_tot = pred["poly"].numpy(), pred["total"].numpy()
    y = obs["log_obs"].numpy()
    tr_poly = obs["train"].numpy()

    with open(OUTPUT_DIR / f"phase4_{args.name}_metrics.txt", "w") as fh:
        fh.write(f"{args.name}: bank {n_bank}, {D} summary dims, "
                 f"{args.chains} chains x {args.iters} iters\n\n")
        fh.write("posterior means, RNPE vs non-robust:\n")
        for k, pn in enumerate(names):
            fh.write(f"  {pn:22s} rnpe {post_rob[:, k].mean():+.3f} "
                     f"(sd {post_rob[:, k].std():.3f})   "
                     f"nonrob {post_nonrob[:, k].mean():+.3f} "
                     f"(sd {post_nonrob[:, k].std():.3f})\n")
        fh.write("\nmost-flagged summary dimensions:\n")
        flat_names = [f"{ev_names[e]} {IMPACT_TYPES[c % K]} "
                      f"{'total' if c < K else 'top-poly'}"
                      for e in range(E) for c in range(N_CH)]
        order = torch.argsort(zp.reshape(-1), descending=True)[:15]
        for i in order:
            if zp.reshape(-1)[i] > 0:
                fh.write(f"  {flat_names[i]:52s} P={zp.reshape(-1)[i]:.2f}\n")
        fh.write("\n")
        for k, ty in enumerate(IMPACT_TYPES):
            base = ((obs["impact_index"] == k) & obs["usable"]).numpy()
            for split, lab in ((tr_poly, "train"), (~tr_poly, "test")):
                m = base & split
                if m.any():
                    metrics_block(y, pred_pol, m, f"{ty} / {lab} polygons", fh)

    pd.DataFrame({"tensor": post_rob.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{args.name}_posterior.parquet")
    # the non-robust posterior from the SAME summary NPE -- scoring both is
    # what isolates the denoising effect from the information lost by
    # conditioning on 316 summaries instead of 1308 polygon tokens
    pd.DataFrame({"tensor": post_nonrob.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{args.name}_nonrobust_posterior.parquet")
    pd.DataFrame({"tensor": pred_pol.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{args.name}_predictive_poly.parquet")
    pd.DataFrame({"tensor": pred_tot.reshape(len(pred_tot), -1).tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{args.name}_predictive_total.parquet")
    print(f"saved outputs under {args.name}")


if __name__ == "__main__":
    main()
