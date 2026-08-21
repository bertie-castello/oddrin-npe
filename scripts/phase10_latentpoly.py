"""Phase 10 -- additive polygon random effect on the LATENT damage.

    D_ehj = D^base_ehj + u_ep(j),   u_ep ~ N(0, s_p^2)  or  s_p * t_nu

See npe_oddrin/latentpoly.py for the argument, the cell->polygon assignment
rule, and the two data facts that constrain the design.

**What this is testing.** Phase 8 showed tau is a sponge (mode 4.000 under
U(0, 4), local share 0.892, prediction WORSE). Every competitor tried so far
acts on reported counts and cannot create deaths where the mean model gives
p ~ 0 -- which Phase 1 showed is exactly where the data disagrees (66.7% of
nonzero-mortality polygons with max MMI < 5 sit above the predictive, vs 0%
above MMI 7). Acting before the fragility link can. The question is whether
s_p > 0 AND tau comes off its bound.

**Read the outputs in this order** -- the same discipline Phase 7 needed, and
for the same reason (a parameter the data cannot see produces a confident-
looking posterior that is just the prior):

  1. `phase10_<name>_control.png` -- posteriors at SIMULATED data with known
     s_p in {0.0, 0.4, 1.2}, several replicates each. The slope of E[s_p|x] on
     the truth is the number to trust: 1 = recovered, 0 = no information. s_p
     is identified only from the 45 multi-polygon TRAINING events, so this is
     a real risk, not a formality.
  2. The NEGATIVE CONTROL inside that panel (truth s_p = 0). Asserted, not
     eyeballed: if s_p does not come back near 0 when it IS 0, a large
     real-data s_p is an artefact.
  3. `phase10_<name>_errorstructure.png` -- the three-way variance split
     (event / polygon / local) against ABC-SMC's and the null model's.
  4. Only then the real-data posterior and the test metrics.

Usage:
    python scripts/phase10_latentpoly.py --variant latentpoly     # 13 params
    python scripts/phase10_latentpoly.py --variant latentpoly_t   # 14 params
    python scripts/phase10_latentpoly.py --variant latentpoly --skip-train

Artefacts (outputs/): phase10_<name>_{control,posteriors,errorstructure,loss,
predcheck}.png, phase10_<name>_{metrics.txt,summary.csv,meta.json},
phase10_<name>_{posterior,predictive_poly,predictive_total}.parquet.
The posterior parquet is discovered automatically by phase5_compare.py.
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

from _phase5 import Setup, finalize, heldout_crps, sbc_coverage
from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, PARAM_NAMES, resolve_sim_device
from npe_oddrin.flows import ParamTransform
from npe_oddrin.latentpoly import (S_P_MAX, LatentPolyPrior, LatentPolyTPrior,
                                   assignment_summary, latent_shares)
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe

VARIANT_INFO = {
    # variant -> (prior factory, null-model posterior parquet, bank seed0)
    "latentpoly":   (LatentPolyPrior, "phase2_npe_subnat_posterior.parquet",
                     41000),
    "latentpoly_t": (LatentPolyTPrior, "phase2_npe_student_posterior.parquet",
                     43000),
}

# Truth values for the identifiability control. 0.0 IS the negative control --
# it is one of the ladder rungs rather than a separate run, so the slope and
# the "does it come back to zero" question are answered by the same draws.
CONTROL_S_P = (0.0, 0.4, 1.2)

# Reference points from PHASE_LOG, for the metrics file and the plots.
REF = {"npe_subnat": {"tau": 1.758, "sigma": 0.492, "local_share": 0.75,
                      "poly_crps": 0.0594, "poly_resid_big": 1.616},
       "npe_student": {"tau": 1.676, "sigma": 0.468, "local_share": 0.73},
       "npe_tauhi40": {"tau": 3.148, "sigma": 0.369, "local_share": 0.892},
       "npe_contam": {"tau": 1.508},
       "abcsmc": {"tau": 0.921, "sigma": 0.772, "local_share": 0.43}}


def col(post, k):
    c = post[:, k]
    return dict(mean=float(c.mean()), sd=float(c.std()),
                q05=float(c.quantile(0.05)), q50=float(c.quantile(0.5)),
                q95=float(c.quantile(0.95)))


def load_reference_posteriors(null_file, want_abc=True):
    """-> {label: theta} for whatever reference is on disk. Both are optional:
    the pod has neither the ABC-SMC archive nor the Phase 2 parquets, and a
    missing reference drops a curve, never the run."""
    refs = {}
    p = OUTPUT_DIR / null_file
    if p.exists():
        arr = np.array(pd.read_parquet(p)["tensor"].tolist(), dtype=np.float32)
        label = null_file.split("_posterior")[0].replace("phase2_", "")
        refs[f"{label} (s_p=0 null)"] = torch.tensor(arr)
    else:
        print(f"! null-model posterior {null_file} not found -- overlay omitted",
              flush=True)
    if want_abc:
        try:
            from phase3_eval import load_abcsmc_posterior
            theta_abc, meta = load_abcsmc_posterior(4000)
            refs["ABC-SMC"] = theta_abc
            print(f"ABC-SMC reference loaded (step {meta['step']})", flush=True)
        except Exception as exc:
            print(f"! ABC-SMC reference unavailable ({type(exc).__name__}: "
                  f"{exc}) -- overlay omitted", flush=True)
    return refs


def control_theta(setup, post):
    """Base theta for the control: the model's OWN posterior mean.

    The Phase 7 lesson. A control run at THETA_REF (tau = 0.33, local variance
    share 0.10) asks whether the data pins a component that is barely present,
    and its null verdict was close to vacuous. The posterior mean is the regime
    the model actually occupies.
    """
    return post.mean(dim=0)[:setup.dim].clone()


def control_posteriors(model, sim, setup, theta_base, s_p_index, n_draw,
                       reps=10, seed=123):
    """Posteriors at simulated observations with known s_p.

    `reps` independent datasets per value: one simulated dataset gives one noisy
    posterior, and a separation of 0.1 means nothing if the replicate spread is
    also 0.1. Phase 7 needed 10 -- at 3 reps two runs disagreed about whether
    there was any signal at all.
    """
    pooled, means = {}, {}
    for k, s_p in enumerate(CONTROL_S_P):
        theta = theta_base.clone()[None, :]
        theta[0, s_p_index] = s_p
        draws = []
        for r in range(reps):
            out = sim.simulate(theta, subset="All", seed=seed + 100 * k + r)
            poly = out["poly"][:, setup.poly_is_train].contiguous()
            total = out["total"][:, setup.train_ev_mask].contiguous()
            draws.append(model.sample(n_draw, poly, total))
        pooled[s_p] = torch.cat(draws)
        means[s_p] = [float(d[:, s_p_index].mean()) for d in draws]
    return pooled, means


def plot_control(pooled, means, theta_base, s_p_index, name):
    """The panel to read first. Left: does the posterior for s_p move when the
    truth moves? Right: the negative control, truth s_p = 0."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for s_p, post in pooled.items():
        c = plt.get_cmap("viridis")(s_p / S_P_MAX * 0.85)
        axes[0].hist(post[:, s_p_index].numpy(), bins=40, range=(0, S_P_MAX),
                     density=True, alpha=0.5, color=c,
                     label=f"true s_p = {s_p:.1f}")
        axes[0].axvline(s_p, color=c, ls="--", lw=1.4)
        axes[0].plot(means[s_p], [0.06] * len(means[s_p]), "v", color=c, ms=6,
                     mec="k", mew=0.4, clip_on=False)
    axes[0].axhline(1.0 / S_P_MAX, color="k", ls=":", lw=1)
    axes[0].set_title("s_p posterior at known s_p\n"
                      "(dotted line = the U(0, %.1f) prior)" % S_P_MAX,
                      fontsize=9)
    axes[0].set_xlabel("s_p")
    axes[0].legend(fontsize=7)

    xs = np.repeat(list(means.keys()), [len(v) for v in means.values()])
    ys = np.concatenate([np.asarray(v) for v in means.values()])
    fit = np.polyfit(xs, ys, 1)
    resid = ys - np.polyval(fit, xs)
    slope = float(fit[0])
    slope_se = float(np.sqrt((resid ** 2).sum() / max(len(xs) - 2, 1)
                             / ((xs - xs.mean()) ** 2).sum()))
    axes[1].plot(xs, ys, "o", ms=5, alpha=0.7)
    grid = np.linspace(0, max(CONTROL_S_P), 50)
    axes[1].plot(grid, np.polyval(fit, grid), "-", color="tab:red",
                 label=f"slope {slope:.2f} +- {slope_se:.2f}")
    axes[1].plot(grid, grid, ":", color="k", label="perfect recovery")
    axes[1].set_xlabel("true s_p")
    axes[1].set_ylabel("posterior mean s_p")
    axes[1].set_title("recovery\n(slope 1 = identified, 0 = no information)",
                      fontsize=9)
    axes[1].legend(fontsize=7)

    # tau under the control, as a function of the true s_p. If the channel
    # works as intended, simulated data with a LARGER true s_p should pull the
    # fitted tau DOWN -- the mechanism the real-data test is asking about,
    # verified where the truth is known.
    for s_p, post in pooled.items():
        c = plt.get_cmap("viridis")(s_p / S_P_MAX * 0.85)
        axes[2].hist(post[:, 1].numpy(), bins=40, density=True, alpha=0.5,
                     color=c, label=f"true s_p = {s_p:.1f}")
    axes[2].axvline(float(theta_base[1]), color="k", ls="--", lw=1.2,
                    label="tau used to simulate")
    axes[2].set_title("tau at known s_p\n(does a real s_p pull tau down?)",
                      fontsize=9)
    axes[2].set_xlabel("tau")
    axes[2].legend(fontsize=7)

    tau_c = float(theta_base[1])
    fig.suptitle(f"{name}: IDENTIFIABILITY CONTROL -- simulated data at known "
                 f"s_p (control tau = {tau_c:.2f}). s_p is identified from the "
                 f"45 multi-polygon training events only.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase10_{name}_control.png", dpi=150)
    plt.close(fig)
    return slope, slope_se, float(np.corrcoef(xs, ys)[0, 1])


def plot_posteriors(post, refs, names, name):
    d = post.shape[1]
    ncol = 4
    nrow = int(np.ceil(d / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 2.6 * nrow),
                             squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= d:
            ax.axis("off")
            continue
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.55,
                color="tab:red", label=name)
        if k < len(PARAM_NAMES):
            for j, (lab, th) in enumerate(refs.items()):
                if th.shape[1] > k:
                    ax.hist(th[:, k].numpy(), bins=40, density=True, alpha=0.4,
                            color=f"tab:{['blue', 'green', 'orange'][j % 3]}",
                            label=lab)
        ax.set_title(names[k] if k < len(names) else f"p{k}", fontsize=9)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"{name}: posterior marginals vs the s_p=0 null model"
                 + (" and ABC-SMC" if "ABC-SMC" in refs else ""))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase10_{name}_posteriors.png", dpi=150)
    plt.close(fig)


def plot_error_structure(post, refs, s_p_index, name):
    """The money plot: where the latent variance goes once polygons have their
    own term. sigma is NOT comparable across models here (103/170 events have
    one polygon, where sigma and s_p are confounded) -- sd_event_eff is."""
    panels = [("sigma", "sigma  (event-wide scale)"),
              ("sd_event_eff", "sqrt(sigma^2 + s_p^2)\n"
                               "(what a 1-polygon event sees; compare to other "
                               "models' sigma)"),
              ("tau", "tau  (local scale)  -- prior bound 2.0"),
              ("s_p", f"s_p  (polygon effect sd)  -- prior U(0, {S_P_MAX})"),
              ("sd_total", "total latent sd"),
              ("local_share", "local variance share\n(ABC-SMC 0.43, "
                              "npe_subnat 0.75, npe_tauhi40 0.89)"),
              ("poly_share", "polygon variance share  (0 in every other model)"),
              ("event_share", "event variance share")]
    mine = latent_shares(post, s_p_index)
    ref_s = {lab: latent_shares(th, th.shape[1] + 99)     # forces s_p = 0
             for lab, th in refs.items()}

    fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.hist(mine[key].numpy(), bins=40, density=True, alpha=0.55,
                color="tab:red", label=name)
        for j, (lab, s) in enumerate(ref_s.items()):
            if key in ("s_p", "poly_share"):
                continue                    # no counterpart: they are 0 there
            v = s[key].numpy()
            ax.hist(v, bins=40, density=True, alpha=0.4,
                    color=f"tab:{['blue', 'green', 'orange'][j % 3]}", label=lab)
        if key == "tau":
            ax.axvline(2.0, color="k", ls="--", lw=1.2)
        if key == "local_share":
            ax.axvline(REF["abcsmc"]["local_share"], color="k", ls=":", lw=1.2)
        if key == "s_p":
            ax.axhline(1.0 / S_P_MAX, color="k", ls=":", lw=1)   # the prior
        ax.set_title(title, fontsize=8.5)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle(f"{name}: latent variance decomposition. The result being "
                 f"looked for is poly_share clearly > 0 WITH local_share "
                 f"falling toward ABC-SMC's 0.43 (dotted).")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase10_{name}_errorstructure.png", dpi=150)
    plt.close(fig)

    rows = []
    for lab, s in [(name, mine)] + list(ref_s.items()):
        row = {"model": lab}
        for key, _ in panels:
            if key in s:
                row[key] = float(s[key].mean())
                row[f"{key}_sd"] = float(s[key].std())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(VARIANT_INFO),
                    default="latentpoly")
    ap.add_argument("--name", default=None)
    ap.add_argument("--rule", choices=["finest", "first"], default="finest",
                    help="cell->polygon assignment for the 3.4%% of cells in "
                         "more than one polygon (see latentpoly.py)")
    ap.add_argument("--rest-effect", action="store_true",
                    help="give the 0.7%% of cells in NO polygon their own "
                         "shared per-event effect (off by default: they enter "
                         "the total but no polygon)")
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None,
                    help="sims per simulate() call when building the bank "
                         "(default 1024 on cuda, 64 on cpu)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--control-samples", type=int, default=1000)
    ap.add_argument("--control-reps", type=int, default=10)
    ap.add_argument("--sbc-obs", type=int, default=40)
    ap.add_argument("--crps-obs", type=int, default=15)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="simulator device")
    ap.add_argument("--no-abc", action="store_true")
    ap.add_argument("--skip-sbc", action="store_true")
    ap.add_argument("--skip-control", action="store_true",
                    help="NOT recommended: the control is what makes the "
                         "real-data s_p interpretable")
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse cache/<name>.pt and only redo the analysis")
    args = ap.parse_args()

    name = args.name or f"npe_{args.variant}"
    prior_fac, null_file, seed0 = VARIANT_INFO[args.variant]
    device = resolve_sim_device(args.device)

    # --- setup, with the assignment options threaded into the simulator ------
    setup = Setup(args.variant, load_bank=False)
    from _phase5 import VARIANTS
    sim_cls = VARIANTS[args.variant][0]
    setup.sim = sim_cls(setup.events, rule=args.rule,
                        rest_effect=args.rest_effect, device=device)
    prior = prior_fac()
    s_p_index = setup.dim - 1              # s_p is always the last column
    names = setup.param_names

    asg = assignment_summary(setup.events, args.rule)
    bdir = CACHE_DIR / VARIANTS[args.variant][2]
    if args.rule != "finest" or args.rest_effect:
        # a bank is only valid for the assignment it was simulated under
        bdir = Path(f"{bdir}_{args.rule}" + ("_rest" if args.rest_effect else ""))
    print(f"variant={args.variant} name={name} device={device}\n"
          f"bank_dir={bdir}\n"
          f"assignment: rule={args.rule} rest_effect={args.rest_effect}; "
          f"{asg['frac_covered']:.3%} of cells in >=1 polygon, "
          f"{asg['frac_multi_covered']:.3%} in >1; "
          f"{asg['n_events_multi_polygon']} of "
          f"{asg['n_events_multi_polygon'] + asg['n_events_single_polygon']} "
          f"events have >1 polygon (the only ones that identify s_p)",
          flush=True)

    # --- train ---------------------------------------------------------------
    train_min = float("nan")
    hist = None
    if args.skip_train:
        model = load_model(setup.events, name)
        ck = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)
        meta = ck.get("meta", {})
        n_bank = int(meta.get("n_sims", 0))
        if meta.get("rule", args.rule) != args.rule or \
                bool(meta.get("rest_effect", args.rest_effect)) != args.rest_effect:
            raise SystemExit(
                f"cache/{name}.pt was trained with rule={meta.get('rule')} "
                f"rest_effect={meta.get('rest_effect')}, but rule={args.rule} "
                f"rest_effect={args.rest_effect} was requested. Scoring it "
                f"through a different assignment would misstate its predictive.")
        print(f"loaded cache/{name}.pt (--skip-train, {n_bank} sims)", flush=True)
    else:
        batch = args.batch if args.batch is not None else (
            1024 if device.type == "cuda" else 64)
        t0 = time.time()
        simbank.build(args.bank_target, setup.events, batch=batch,
                      sim=setup.sim, prior=prior, bank_dir=bdir, seed0=seed0)
        bank = simbank.load(args.max_sims, bank_dir=bdir)
        n_bank = bank["theta"].shape[0]
        print(f"bank: {n_bank} sims ({(time.time()-t0)/60:.1f} min this run)",
              flush=True)
        poly_x = bank["poly"][:, setup.poly_is_train].contiguous()
        event_x = bank["total"][:, setup.train_ev_mask].contiguous()

        # --seed must control initial weights as well as the later split and
        # minibatch order inside train_npe.
        torch.manual_seed(args.seed)
        model = NPEModel(setup.events, subset="Train", use_poly=True,
                         dim=setup.dim,
                         transform=ParamTransform(setup.dim, setup.bounds))
        t0 = time.time()
        hist = train_npe(model, bank["theta"], poly_x, event_x,
                         max_epochs=args.epochs, patience=args.patience,
                         seed=args.seed)
        train_min = (time.time() - t0) / 60
        print(f"training done in {train_min:.1f} min, "
              f"best val {hist['best_val']:.4f}", flush=True)
        save_model(model, name, meta={"n_sims": n_bank, "variant": args.variant,
                                      "rule": args.rule,
                                      "rest_effect": args.rest_effect,
                                      "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "train_minutes": train_min})
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase10_{name}_loss.png", dpi=130)
        plt.close(fig)

    # --- 1. the real posterior (drawn first: the control is centred on it) ---
    torch.manual_seed(args.seed + 777)
    setup.sim.reset_rng_buffers()
    post = model.sample(args.post_samples, setup.poly_x_o, setup.event_x_o)

    # --- 2. identifiability control + negative control (READ THIS FIRST) -----
    slope = slope_se = corr = float("nan")
    negctrl = float("nan")
    if not args.skip_control:
        th_c = control_theta(setup, post)
        print(f"\ncontrol: base theta = posterior mean (tau {float(th_c[1]):.3f}), "
              f"{args.control_reps} replicate datasets per s_p in "
              f"{CONTROL_S_P} ...", flush=True)
        pooled, means = control_posteriors(
            model, setup.sim, setup, th_c, s_p_index, args.control_samples,
            reps=args.control_reps)
        slope, slope_se, corr = plot_control(pooled, means, th_c, s_p_index,
                                             name)
        print("  true s_p -> mean posterior mean over reps [per-rep]:")
        for s_p, v in means.items():
            print(f"    {s_p:.1f} -> {np.mean(v):.3f}  "
                  f"[{', '.join(f'{x:.3f}' for x in v)}]")
        print(f"  slope of E[s_p|x] on true s_p: {slope:.3f} +- {slope_se:.3f} "
              f"(r = {corr:.2f}).  1.0 = recovered, 0.0 = no information",
              flush=True)
        negctrl = float(np.mean(means[0.0]))
        print(f"  NEGATIVE CONTROL (truth s_p = 0): mean posterior s_p = "
              f"{negctrl:.3f}   [prior mean {S_P_MAX / 2:.3f}]", flush=True)
        if slope < 0.3:
            print("  ! WARNING: s_p is weakly identified. A real-data value is "
                  "largely prior and nothing below is evidence.", flush=True)
        assert negctrl < 0.6 * (S_P_MAX / 2), (
            f"negative control failed: s_p comes back at {negctrl:.3f} when the "
            f"truth IS 0, so a large real-data s_p would not be evidence of "
            f"anything")

    # --- 3. error structure vs the null model and ABC-SMC --------------------
    refs = load_reference_posteriors(null_file, want_abc=not args.no_abc)
    plot_posteriors(post, refs, names, name)
    summ = plot_error_structure(post, refs, s_p_index, name)
    summ.to_csv(OUTPUT_DIR / f"phase10_{name}_summary.csv", index=False)
    print("\nlatent variance decomposition:")
    print(summ[[c for c in summ.columns if not c.endswith("_sd")]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- 4. the verdict ------------------------------------------------------
    def sample_fn(p, t, n):
        return model.sample(n, p, t)

    c50 = c90 = c95 = float("nan")
    if not args.skip_sbc:
        c50, c90, c95 = sbc_coverage(sample_fn, setup, n_obs=args.sbc_obs,
                                     n_draw=300)
    ho = heldout_crps(sample_fn, setup, n_obs=args.crps_obs, n_draw=200)

    sh = latent_shares(post, s_p_index)
    sp, tau, sig = col(post, s_p_index), col(post, 1), col(post, 0)
    p_sp_small = float((post[:, s_p_index] < 0.05).float().mean())
    p_tau_hi = float((post[:, 1] > 1.8).float().mean())
    null_tau = (REF["npe_student"]["tau"] if args.variant.endswith("_t")
                else REF["npe_subnat"]["tau"])

    print(f"\nREAL DATA")
    print(f"  s_p          {sp['mean']:.3f} +- {sp['sd']:.3f}   90% CI "
          f"[{sp['q05']:.3f}, {sp['q95']:.3f}]   P(s_p < 0.05) = {p_sp_small:.3f}")
    print(f"  tau          {tau['mean']:.3f} +- {tau['sd']:.3f}   "
          f"(null {null_tau}, npe_contam {REF['npe_contam']['tau']}, "
          f"ABC-SMC {REF['abcsmc']['tau']})   P(tau > 1.8) = {p_tau_hi:.3f}")
    print(f"  sigma        {sig['mean']:.3f} +- {sig['sd']:.3f}   "
          f"sd_event_eff {float(sh['sd_event_eff'].mean()):.3f}  "
          f"(ABC-SMC sigma {REF['abcsmc']['sigma']})")
    print(f"  shares       event {float(sh['event_share'].mean()):.3f} / "
          f"polygon {float(sh['poly_share'].mean()):.3f} / "
          f"local {float(sh['local_share'].mean()):.3f}"
          f"   (ABC-SMC local {REF['abcsmc']['local_share']})")

    real_sp = sp["mean"] > 0.1 and p_sp_small < 0.1
    moved = tau["mean"] < null_tau - 0.15
    # No verdict without a passing control. A flow that has not learned s_p
    # returns the prior -- mean 1.0, 90% CI covering most of U(0, 2) -- which
    # trips `real_sp` and reads exactly like a discovery. This is the trap
    # Phase 8 fell into ("the smoke test printed a confident verdict on an
    # untrained flow"), and --skip-control walks straight back into it.
    if args.skip_control or not (slope >= 0.3):
        why = ("--skip-control was passed" if args.skip_control
               else f"the control slope is {slope:.2f} (< 0.3)")
        print(f"  => NO VERDICT: {why}, so s_p is not shown to be identifiable "
              f"and the numbers above are consistent with the prior. Re-run "
              f"with the control before reading anything into them.")
    elif real_sp and moved:
        print("  => WORKED: the polygon effect is clearly nonzero AND tau fell. "
              "Part of what tau was absorbing is between-polygon heterogeneity "
              "on the latent scale. Check the predictive metrics below -- Phase "
              "8's warning is that a better-looking error structure can still "
              "predict worse.")
    elif real_sp:
        print("  => s_p nonzero but tau did NOT fall. The two are describing "
              "different things: the polygon effect is additional structure "
              "rather than a competitor for the sponge.")
    elif moved:
        print("  => tau fell without s_p: suspicious. Check the control slope "
              "before reading anything into this.")
    else:
        print("  => s_p ~ 0. The data reject an additive polygon random effect "
              "on latent damage; tau is not absorbing this either.")
    print(flush=True)

    extra = [
        f"additive polygon random effect on latent damage, s_p ~ U(0, {S_P_MAX})"
        + ("  (Student-t, shared nu)" if args.variant.endswith("_t")
           else "  (Gaussian)"),
        f"cell->polygon rule                {args.rule}, rest_effect="
        f"{args.rest_effect}; {asg['frac_covered']:.3%} of cells covered, "
        f"{asg['frac_multi_covered']:.3%} multiply covered",
        f"identified from                   "
        f"{asg['n_events_multi_polygon']} multi-polygon events "
        f"(103/170 events have 1 polygon, where s_p and sigma are confounded)",
        f"bank                              {n_bank} sims ({bdir.name})",
        f"best val NLL                      "
        f"{(hist or {}).get('best_val', float('nan'))}",
        f"held-out predictive poly-CRPS     {ho:.4f}",
        f"SBC coverage 50/90/95             {c50:.3f} {c90:.3f} {c95:.3f}",
        "",
        "IDENTIFIABILITY CONTROL (read before the rest):",
        f"  slope of E[s_p|x] on true s_p   {slope:.3f} +- {slope_se:.3f} "
        f"(r = {corr:.2f}); 1 = recovered, 0 = no information",
        f"  negative control (truth 0)      {negctrl:.3f}  "
        f"[prior mean {S_P_MAX / 2:.3f}]",
        "",
        "THE TEST:",
        f"  s_p           {sp['mean']:.3f} (sd {sp['sd']:.3f}), 90% CI "
        f"[{sp['q05']:.3f}, {sp['q95']:.3f}], P(s_p < 0.05) = {p_sp_small:.3f}",
        f"  tau           {tau['mean']:.3f} (sd {tau['sd']:.3f})  vs null "
        f"{null_tau}, npe_contam {REF['npe_contam']['tau']}, ABC-SMC "
        f"{REF['abcsmc']['tau']};  P(tau > 1.8) = {p_tau_hi:.3f}",
        f"  sigma         {sig['mean']:.3f}, sd_event_eff "
        f"{float(sh['sd_event_eff'].mean()):.3f}, sd_total "
        f"{float(sh['sd_total'].mean()):.3f}",
        f"  var shares    event {float(sh['event_share'].mean()):.3f} / "
        f"polygon {float(sh['poly_share'].mean()):.3f} / local "
        f"{float(sh['local_share'].mean()):.3f}   "
        f"(ABC-SMC local {REF['abcsmc']['local_share']}, npe_subnat 0.75, "
        f"npe_tauhi40 0.892)",
    ]

    m = finalize(name, post, setup, sim=setup.sim, param_names=names,
                 header=(f"Additive polygon random effect on latent damage. "
                         f"Nested: s_p = 0 is "
                         f"{'npe_student' if args.variant.endswith('_t') else 'npe_subnat'}"
                         f".\nbank {n_bank}, train {train_min:.1f} min, "
                         f"variant {args.variant}"),
                 extra_lines=extra, plot_posterior=False, phase="10",
                 n_pred=args.n_pred)

    (OUTPUT_DIR / f"phase10_{name}_meta.json").write_text(json.dumps({
        "variant": args.variant, "name": name, "rule": args.rule,
        "rest_effect": args.rest_effect, "n_sims": n_bank, "seed": args.seed,
        "train_minutes": train_min, "best_val": (hist or {}).get("best_val"),
        "assignment": asg,
        "s_p": sp, "tau": tau, "sigma": sig,
        "p_s_p_below_0p05": p_sp_small, "p_tau_above_1p8": p_tau_hi,
        "shares": {k: float(sh[k].mean()) for k in
                   ("event_share", "poly_share", "local_share")},
        "sd_event_eff": float(sh["sd_event_eff"].mean()),
        "sd_total": float(sh["sd_total"].mean()),
        "control_slope": slope, "control_slope_se": slope_se,
        "control_corr": corr, "negative_control_s_p": negctrl,
        "heldout_poly_crps": ho,
        "sbc_coverage": {"c50": c50, "c90": c90, "c95": c95},
        "test_metrics": m,
    }, indent=2))
    print(f"\nwrote outputs/phase10_{name}_*  (5 figures, metrics, parquet)")


if __name__ == "__main__":
    main()
