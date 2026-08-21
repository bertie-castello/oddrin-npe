"""Phase 7 -- two-scale local error field: does tau stop railing?

The diagnosis (see npe_oddrin/twoscale.py for the full argument and the table):
every NPE that conditions on polygon-level mortality puts ~75% of the latent
variance into the local field and drives tau to its prior bound, while ABC-SMC
and the two models that never see within-event structure sit at ~42%. The total
latent sd sigma*sqrt(1+tau^2) is the same (~1.0) in all of them. That is an
allocation problem, and with rho_h pinned at 1 degree -- far longer than the
0.24 deg median polygon scale -- amplitude is the only knob the field has.

This script fits the model that gives it a second knob:

    xi_j = tau*sigma*( sqrt(w) Z_short,j + sqrt(1-w) Z_long,j ),   w ~ U(0,1)

and reports the three things needed to interpret the answer:

  1. CONTROL FIRST. Posteriors conditioned on SIMULATED data at known
     w in {0.1, 0.5, 0.9}. If those three do not separate, w is not identified
     and the real-data posterior means nothing -- read this panel before any
     other. (This is the same trap as reading the GBI family's sigma/tau
     marginals, which are numerically indistinguishable from their prior.)
  2. The real-data posterior, overlaid on its exact null model (npe_subnat for
     `twoscale`, npe_student for `twoscale_t` -- both are this model at w = 0)
     and on ABC-SMC where the archive is available.
  3. Derived error structure: sigma, tau, sigma*sqrt(1+tau^2), the local
     variance share, w, and the half-correlation range in degrees -- the last
     being what w actually means physically, against the 0.24 / 0.69 deg
     polygon scales.

Usage:
    python scripts/phase7_twoscale.py --variant twoscale      # 13 params
    python scripts/phase7_twoscale.py --variant twoscale_t    # 14 params
    python scripts/phase7_twoscale.py --variant twoscale --rho-short 0.05
    python scripts/phase7_twoscale.py --variant twoscale --skip-train  # replot

Artefacts (outputs/): phase7_<name>_{control,posteriors,errorstructure,loss,
predcheck}.png, phase7_<name>_{metrics.txt,summary.csv,meta.json},
phase7_<name>_{posterior,predictive_poly,predictive_total}.parquet.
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

from _phase5 import Setup, finalize
from npe_oddrin import simbank
from npe_oddrin.config import (CACHE_DIR, OUTPUT_DIR, PARAM_NAMES, RHO_H,
                               THETA_REF, resolve_sim_device)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.twoscale import (RHO_SHORT, TwoScalePrior,
                                 TwoScaleStudentTSimulator, TwoScaleTPrior,
                                 half_correlation_range, latent_summaries)
from npe_oddrin.twoscale import bank_dir as twoscale_bank_dir

VARIANT_INFO = {
    # variant -> (simulator class, prior factory, null-model posterior parquet,
    #             seed0 for the bank)
    "twoscale":   (None, TwoScalePrior, "phase2_npe_subnat_posterior.parquet",
                   31000),
    "twoscale_t": (TwoScaleStudentTSimulator, TwoScaleTPrior,
                   "phase2_npe_student_posterior.parquet", 33000),
}

# w values for the identifiability control. Chosen inside the prior support and
# far enough apart that separation is visible if it exists at all.
CONTROL_W = (0.1, 0.5, 0.9)

# Measured on the 1078 non-empty polygons (see twoscale.py) -- drawn on every
# range plot so a fitted range can be read against the scale that matters.
POLY_SCALE_AREA, POLY_SCALE_BBOX = 0.241, 0.691


def load_reference_posteriors(null_file, want_abc=True):
    """-> {label: (theta, param_names)} for whatever reference is on disk.

    Both references are optional by design: the pod never receives the 62 MB
    ABC-SMC archive, and it only has the Phase 2 parquets if Phase 2 was run
    there. A missing reference drops a curve, never the run.
    """
    refs = {}
    p = OUTPUT_DIR / null_file
    if p.exists():
        arr = np.array(pd.read_parquet(p)["tensor"].tolist(), dtype=np.float32)
        label = null_file.split("_posterior")[0].replace("phase2_", "")
        refs[f"{label} (w=0 null)"] = torch.tensor(arr)
    else:
        print(f"! null-model posterior {null_file} not found -- "
              "overlay will be omitted", flush=True)
    if want_abc:
        try:
            from phase3_eval import load_abcsmc_posterior
            theta_abc, meta = load_abcsmc_posterior(4000)
            refs["ABC-SMC"] = theta_abc
            print(f"ABC-SMC reference loaded (step {meta['step']})", flush=True)
        except Exception as exc:                      # archive absent on the pod
            print(f"! ABC-SMC reference unavailable ({type(exc).__name__}: "
                  f"{exc}) -- overlay will be omitted", flush=True)
    return refs


def control_theta(kind, setup, post=None):
    """Base theta for the identifiability control -- everything but w.

    THIS CHOICE DECIDES WHETHER THE CONTROL MEANS ANYTHING. w reshapes the LOCAL
    field, so a theta whose local field carries little variance cannot possibly
    reveal w, however well the flow is trained. THETA_REF has tau = 0.3325, i.e.
    a local variance share of tau^2/(1+tau^2) = 0.10 -- so the original
    `--control-theta ref` run was asking whether the data pins the shape of a
    component that is barely present, and its "w is unidentified" verdict was
    close to vacuous. The default is therefore the model's OWN posterior mean,
    where tau ~ 1.4-1.6 and the local field carries 65-72% of the variance:
    the regime the posterior actually occupies.
    """
    dim = setup.dim
    if kind == "posterior":
        if post is None:
            raise ValueError("control_theta('posterior') needs the posterior")
        return post.mean(dim=0)[:dim].clone()
    theta = torch.zeros(dim)
    theta[:len(THETA_REF)] = THETA_REF
    if dim == 14:                          # Student-t variant: nu at index 12
        theta[12] = 18.6                   # npe_student's posterior mean
    return theta


def control_posteriors(model, sim, setup, theta_base, w_index, n_draw,
                       reps=3, seed=123):
    """Posteriors at simulated observations with known w -> {w: (pooled, means)}.

    `reps` independent datasets per w, because one simulated dataset gives one
    noisy posterior and the whole conclusion rests on comparing three of them:
    a separation of 0.10 means nothing if the replicate spread is also 0.10.
    The pooled draws are what the histogram shows; the per-replicate means are
    what the separation is judged against.
    """
    out, means, per_rep = {}, {}, {}
    for k, w in enumerate(CONTROL_W):
        theta = theta_base.clone()[None, :]
        theta[0, w_index] = w
        draws = []
        for r in range(reps):
            sim_out = sim.simulate(theta, subset="All",
                                   seed=seed + 100 * k + r)
            poly = sim_out["poly"][:, setup.poly_is_train].contiguous()
            total = sim_out["total"][:, setup.train_ev_mask].contiguous()
            draws.append(model.sample(n_draw, poly, total))
        out[w] = torch.cat(draws)
        means[w] = [float(d[:, w_index].mean()) for d in draws]
        per_rep[w] = draws
    return out, means, per_rep


def plot_control(ctrl, ctrl_means, per_rep, theta_base, w_index, names,
                 name, rho_short):
    """The panel to read first: does conditioning on data generated at a known
    w move the posterior for w?"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    prior_sd = 1.0 / np.sqrt(12.0)          # sd of U(0,1)
    tau_c = float(theta_base[1])
    share_c = tau_c ** 2 / (1 + tau_c ** 2)

    for w, post in ctrl.items():
        col = plt.get_cmap("viridis")(w * 0.85)
        axes[0].hist(post[:, w_index].numpy(), bins=40, range=(0, 1),
                     density=True, alpha=0.5, color=col,
                     label=f"true w = {w:.1f}")
        axes[0].axvline(w, color=col, ls="--", lw=1.4)
        # per-replicate posterior means: separation is only real if these
        # cluster tighter than the gaps between the w groups
        axes[0].plot(ctrl_means[w], [0.06] * len(ctrl_means[w]), "v",
                     color=col, ms=6, mec="k", mew=0.4, clip_on=False)
        hr = half_correlation_range(post[:, w_index], rho_short, RHO_H).numpy()
        axes[1].hist(hr, bins=40, density=True, alpha=0.5, color=col,
                     label=f"true w = {w:.1f}")
        axes[1].axvline(float(half_correlation_range(w, rho_short, RHO_H)),
                        color=col, ls="--", lw=1.4)
    axes[0].axhline(1.0, color="k", ls=":", lw=1)
    axes[0].set_title("w posterior at known w\n(flat line = the U(0,1) prior)",
                      fontsize=9)
    axes[0].set_xlabel("w"); axes[0].legend(fontsize=7)
    for x, lab in ((POLY_SCALE_AREA, "polygon"), (POLY_SCALE_BBOX, "bbox")):
        axes[1].axvline(x, ls=":", color="grey", lw=1)
        axes[1].annotate(lab, (x, axes[1].get_ylim()[1] * 0.95), fontsize=6.5,
                         rotation=90, va="top", ha="right", color="grey")
    axes[1].set_title("implied half-correlation range (deg)", fontsize=9)
    axes[1].set_xlabel("h at which field correlation = 0.5")
    axes[1].legend(fontsize=7)

    # Contraction of every parameter: < 1 means the data informs it, ~ 1 means
    # the posterior is the prior. Averaged over the sd of EACH REPLICATE, not
    # of the pooled draws -- pooling mixes posteriors centred at different
    # places, so its sd carries between-replicate variation as well and
    # understates how much a single dataset constrains the parameter.
    contr = np.mean([[d[:, k].std().item() for k in range(d.shape[1])]
                     for draws in per_rep.values() for d in draws], axis=0)
    prior_sds = np.array([0.375, 0.577, 1.155, 0.505] + [0.283] * 8
                         + ([8.083] if len(contr) == 14 else [])
                         + [prior_sd])
    ratio = contr / prior_sds[:len(contr)]
    ypos = np.arange(len(contr))
    axes[2].barh(ypos, ratio, color=["tab:red" if r > 0.9 else "tab:blue"
                                     for r in ratio])
    axes[2].axvline(1.0, color="k", ls="--", lw=1)
    axes[2].set_yticks(ypos)
    axes[2].set_yticklabels(names[:len(contr)], fontsize=7)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("posterior sd / prior sd")
    axes[2].set_title("contraction on simulated data\n(red = uninformed)",
                      fontsize=9)

    fig.suptitle(
        f"{name}: IDENTIFIABILITY CONTROL -- simulated data at known w "
        f"(dashed = truth, triangles = per-replicate posterior means)\n"
        f"control theta has tau = {tau_c:.2f}, local variance share "
        f"{share_c:.2f}"
        + ("   <-- TOO LOW: w reshapes a component that is barely present, "
           "so this control cannot detect it" if share_c < 0.3 else ""),
        fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase7_{name}_control.png", dpi=150)
    plt.close(fig)
    return dict(zip(names[:len(contr)], ratio.tolist()))


def plot_posteriors(post, refs, names, name):
    """Phase-2/Phase-4 style marginal grid, with the null model and ABC-SMC
    overlaid on the 12 shared parameters."""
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
        # references only carry the 12 base params (ABC-SMC's mortality block);
        # nu and w have no counterpart, so those panels show this model alone
        if k < len(PARAM_NAMES):
            for j, (lab, th) in enumerate(refs.items()):
                if th.shape[1] > k:
                    ax.hist(th[:, k].numpy(), bins=40, density=True, alpha=0.4,
                            color=f"tab:{['blue', 'green', 'orange'][j % 3]}",
                            label=lab)
        ax.set_title(names[k] if k < len(names) else f"p{k}", fontsize=9)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"{name}: posterior marginals vs the w=0 null model"
                 + (" and ABC-SMC" if "ABC-SMC" in refs else ""))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase7_{name}_posteriors.png", dpi=150)
    plt.close(fig)


def plot_error_structure(post, refs, w_index, name, rho_short):
    """The money plot: the derived quantities the sigma/tau question is about."""
    panels = [("sigma", "sigma  (event-wide sd)"),
              ("tau", "tau  (local scale)  -- prior bound 2.0"),
              ("sd_total", "sigma*sqrt(1+tau^2)  (total latent sd)"),
              ("local_share", "tau^2/(1+tau^2)  (local variance share)"),
              ("w_short", "w  (short-range weight)"),
              ("half_range", "half-correlation range (degrees)")]
    mine = latent_summaries(post, w_index, rho_short, RHO_H)
    ref_s = {lab: latent_summaries(th, None, rho_short, RHO_H)
             for lab, th in refs.items()}

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.hist(mine[key].numpy(), bins=40, density=True, alpha=0.55,
                color="tab:red", label=name)
        for j, (lab, s) in enumerate(ref_s.items()):
            if key in ("w_short",):
                continue        # no counterpart in a single-scale model
            col = f"tab:{['blue', 'green', 'orange'][j % 3]}"
            v = s[key].numpy()
            # ptp, not std: float32 `full_like` leaves a ~6e-8 std, which a
            # 1e-9 threshold would miss, silently restoring the spike.
            if float(v.max() - v.min()) < 1e-6:
                # half_range is a CONSTANT for a single-scale model (w = 0), and
                # a 40-bin histogram of a constant is a spike that flattens
                # everything else on the axis. Draw it as the line it is.
                ax.axvline(float(v[0]), color=col, lw=2.0, alpha=0.85,
                           label=lab)
            else:
                ax.hist(v, bins=40, density=True, alpha=0.4, color=col,
                        label=lab)
        if key == "tau":
            ax.axvline(2.0, color="k", ls="--", lw=1.2)
        if key == "w_short":
            ax.axhline(1.0, color="k", ls=":", lw=1)   # the U(0,1) prior
        if key == "half_range":
            for x, lab in ((POLY_SCALE_AREA, "median polygon scale"),
                           (POLY_SCALE_BBOX, "median bbox scale")):
                ax.axvline(x, ls=":", color="grey", lw=1)
                ax.annotate(lab, (x, ax.get_ylim()[1] * 0.95), fontsize=6.5,
                            rotation=90, va="top", ha="right", color="grey")
        ax.set_title(title, fontsize=9)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle(f"{name}: latent error structure. The question is whether the "
                 f"local variance share falls toward ABC-SMC's 0.43 and tau "
                 f"comes off its bound.")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase7_{name}_errorstructure.png", dpi=150)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANT_INFO), default="twoscale")
    ap.add_argument("--name", default=None)
    ap.add_argument("--rho-short", type=float, default=RHO_SHORT)
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None,
                    help="sims per simulate() call when building the bank "
                         "(default 1024 on cuda, 64 on cpu)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--control-samples", type=int, default=1000)
    ap.add_argument("--control-theta", choices=["posterior", "ref"],
                    default="posterior",
                    help="base theta for the identifiability control. "
                         "'posterior' (default) = this model's own posterior "
                         "mean, i.e. the regime it actually occupies. 'ref' = "
                         "THETA_REF, whose tau of 0.33 leaves the local field "
                         "at 10%% of the latent variance -- w cannot be "
                         "detected there, so a null result means nothing.")
    ap.add_argument("--control-reps", type=int, default=10,
                    help="independent simulated datasets per w value; the "
                         "spread across them is what the separation between w "
                         "groups has to beat. 3 was too few -- two runs "
                         "disagreed on whether the Student-t model showed any "
                         "signal at all (ratio 0.4 vs 2.8).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="simulator device")
    ap.add_argument("--no-abc", action="store_true",
                    help="skip the ABC-SMC overlay even if the archive is present")
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse cache/<name>.pt and only redo the analysis")
    args = ap.parse_args()

    name = args.name or f"npe_{args.variant}"
    if abs(args.rho_short - RHO_SHORT) > 1e-9 and args.name is None:
        name += f"_r{int(round(args.rho_short * 1000)):04d}"
    sim_cls, prior_fac, null_file, seed0 = VARIANT_INFO[args.variant]
    device = resolve_sim_device(args.device)
    bdir = twoscale_bank_dir(args.rho_short,
                             student_t=args.variant.endswith("_t"))
    print(f"variant={args.variant} name={name} rho_short={args.rho_short} "
          f"device={device}\nbank_dir={bdir}", flush=True)

    # --- setup + a rho_short-aware simulator ---------------------------------
    setup = Setup(args.variant, load_bank=False)
    from _phase5 import VARIANTS
    sim_cls = VARIANTS[args.variant][0]
    setup.sim = sim_cls(setup.events, rho_short=args.rho_short, device=device)
    prior = prior_fac()

    # --- train ---------------------------------------------------------------
    # The bank is needed ONLY for training. --skip-train therefore skips it
    # entirely: a saved checkpoint already carries the embedding's
    # standardisation buffers in its state_dict, so the re-analysis runs on a
    # laptop without a 61k-sim CPU bank build.
    train_min = float("nan")
    if args.skip_train:
        model = load_model(setup.events, name)
        hist = None
        ck = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)
        n_bank = int(ck.get("meta", {}).get("n_sims", 0))
        ck_rho = ck.get("meta", {}).get("rho_short")
        if ck_rho is not None and abs(ck_rho - args.rho_short) > 1e-9:
            raise SystemExit(
                f"cache/{name}.pt was trained at rho_short={ck_rho}, but "
                f"--rho-short={args.rho_short} was requested. Scoring it "
                f"through the wrong field would misstate its predictive.")
        print(f"loaded cache/{name}.pt (--skip-train, {n_bank} sims)",
              flush=True)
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
                                      "rho_short": args.rho_short,
                                      "rho_long": RHO_H, "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "train_minutes": train_min})
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase7_{name}_loss.png", dpi=130)
        plt.close(fig)

    w_index = setup.dim - 1          # w is always the last column
    names = setup.param_names

    # --- 1. real data --------------------------------------------------------
    # Drawn BEFORE the control, because the control's base theta defaults to
    # this posterior's mean -- see control_theta().
    #
    # Seeded explicitly: model.sample() consumes the global RNG, and with
    # --skip-train nothing seeds it beforehand, so two runs of the same command
    # drew different posteriors -> different control base thetas -> different
    # control verdicts. reset_rng_buffers() as well, because the GRF samplers
    # carry a spare field across calls that torch.manual_seed does not clear.
    torch.manual_seed(args.seed + 777)
    setup.sim.reset_rng_buffers()
    post = model.sample(args.post_samples, setup.poly_x_o, setup.event_x_o)

    # --- 2. identifiability control (read this first) ------------------------
    th_c = control_theta(args.control_theta, setup, post)
    tau_c = float(th_c[1])
    share_c = tau_c ** 2 / (1 + tau_c ** 2)
    print(f"\ncontrol: base theta = {args.control_theta} "
          f"(tau {tau_c:.3f}, local variance share {share_c:.2f}), "
          f"{args.control_reps} replicate datasets per w ...", flush=True)
    if share_c < 0.3:
        print("  ! WARNING: the local field carries under 30% of the latent "
              "variance at this theta, so w barely affects the simulated data. "
              "A null result here is uninformative -- use "
              "--control-theta posterior.", flush=True)
    ctrl, ctrl_means, ctrl_reps = control_posteriors(
        model, setup.sim, setup, th_c, w_index, args.control_samples,
        reps=args.control_reps)
    contraction = plot_control(ctrl, ctrl_means, ctrl_reps, th_c, w_index,
                               names, name, args.rho_short)
    w_means = {w: float(np.mean(v)) for w, v in ctrl_means.items()}
    rep_sd = float(np.mean([np.std(v) for v in ctrl_means.values()]))
    spread = max(w_means.values()) - min(w_means.values())
    # Slope of posterior-mean-w on true-w over every (w, replicate) pair. This
    # is the estimate to trust: 1 = w fully recovered, 0 = no information, and
    # unlike `spread` it uses all the replicates rather than three group means.
    xs = np.repeat(list(ctrl_means.keys()), [len(v) for v in ctrl_means.values()])
    ys = np.concatenate([np.asarray(v) for v in ctrl_means.values()])
    slope = float(np.polyfit(xs, ys, 1)[0])
    corr = float(np.corrcoef(xs, ys)[0, 1])
    # sd of the slope under OLS, so the slope can be read against its own noise
    resid = ys - np.polyval(np.polyfit(xs, ys, 1), xs)
    slope_se = float(np.sqrt((resid ** 2).sum() / (len(xs) - 2)
                             / ((xs - xs.mean()) ** 2).sum()))
    print("  true w -> mean posterior mean over reps [per-rep]:")
    for w, v in ctrl_means.items():
        print(f"    {w:.1f} -> {np.mean(v):.3f}  "
              f"[{', '.join(f'{x:.3f}' for x in v)}]")
    print(f"  separation {spread:.3f} vs replicate sd {rep_sd:.3f}  "
          f"(ratio {spread / max(rep_sd, 1e-9):.1f})")
    print(f"  slope of E[w|x] on true w: {slope:.3f} +- {slope_se:.3f} "
          f"(r = {corr:.2f}).  1.0 = fully recovered, 0.0 = no information")
    print(f"  w contraction {contraction.get('w_short', float('nan')):.2f} "
          f"(> 0.9 means w is NOT identified and the real-data w is meaningless)")

    refs = load_reference_posteriors(null_file, want_abc=not args.no_abc)
    plot_posteriors(post, refs, names, name)
    summ = plot_error_structure(post, refs, w_index, name, args.rho_short)
    summ.to_csv(OUTPUT_DIR / f"phase7_{name}_summary.csv", index=False)
    print("\nerror structure:")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # --- 3. predictive check, metrics, parquet (same code as every phase) ----
    tau_hi = float((post[:, 1] > 1.8).float().mean())
    extra = [
        f"rho_short {args.rho_short} deg, rho_long {RHO_H} deg, "
        f"bank {bdir.name}",
        f"w posterior mean {post[:, w_index].mean():.3f} "
        f"(sd {post[:, w_index].std():.3f}; prior sd 0.289)",
        f"implied half-correlation range "
        f"{half_correlation_range(post[:, w_index], args.rho_short, RHO_H).mean():.3f} "
        f"deg  (w=0 gives 0.693; median polygon scale {POLY_SCALE_AREA})",
        f"P(tau > 1.8) = {tau_hi:.3f}   "
        f"[npe_subnat 0.509, npe_student 0.429, ABC-SMC 0.062]",
        f"control base theta = {args.control_theta} (tau {tau_c:.3f}, local "
        f"variance share {share_c:.2f}), {args.control_reps} reps per w: "
        + ", ".join(f"{w:.1f}->{m:.3f}" for w, m in w_means.items())
        + f"   separation {spread:.3f} vs replicate sd {rep_sd:.3f}; "
        + f"slope of E[w|x] on true w = {slope:.3f} +- {slope_se:.3f} "
        + f"(1 = recovered, 0 = no information)",
    ]
    m = finalize(name, post, setup, sim=setup.sim, param_names=names,
                 header=f"bank {n_bank}, train {train_min:.1f} min, "
                        f"variant {args.variant}",
                 extra_lines=extra, plot_posterior=False, phase="7")

    (OUTPUT_DIR / f"phase7_{name}_meta.json").write_text(json.dumps({
        "variant": args.variant, "name": name, "rho_short": args.rho_short,
        "rho_long": RHO_H, "n_sims": n_bank, "seed": args.seed,
        "train_minutes": train_min,
        "best_val": (hist or {}).get("best_val"),
        "w_mean": float(post[:, w_index].mean()),
        "w_sd": float(post[:, w_index].std()),
        "tau_mean": float(post[:, 1].mean()),
        "tau_sd": float(post[:, 1].std()),
        "p_tau_above_1p8": tau_hi,
        "control_theta_kind": args.control_theta,
        "control_tau": tau_c, "control_local_share": share_c,
        "control_reps": args.control_reps,
        "control_w_means": {str(k): v for k, v in w_means.items()},
        "control_w_means_per_rep": {str(k): v for k, v in ctrl_means.items()},
        "control_separation": spread, "control_replicate_sd": rep_sd,
        "control_slope": slope, "control_slope_se": slope_se,
        "control_corr": corr,
        "contraction": contraction,
        "test_metrics": m,
    }, indent=2))
    print(f"\nwrote outputs/phase7_{name}_*  (5 figures, metrics, parquet)")


if __name__ == "__main__":
    main()
