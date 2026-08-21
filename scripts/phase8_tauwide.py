"""Phase 8 -- refit with the tau prior widened from U(0, 2) to U(0, tau_hi).

Does the tau posterior CHASE the bound (tau is a sponge for misspecification)
or SETTLE below it (tau ~ 1.8 is a real mode that U(0, 2) merely clipped)?
See npe_oddrin/tauwide.py for the full framing and for how to read the answer.

Everything except tau's upper limit is unchanged -- same simulator, same
embedding, same flow, same 61,440-sim budget -- so `npe_subnat` (Gaussian) and
`npe_student` (Student-t) are exact nested baselines at tau_hi = 2.

Usage:
    # the run (builds its bank, trains, evaluates, plots)
    python scripts/phase8_tauwide.py --tau-hi 4.0
    python scripts/phase8_tauwide.py --tau-hi 4.0 --variant t

    # the money figure: new posterior vs its U(0,2) baseline vs ABC-SMC
    python scripts/phase8_tauwide.py --summarise

    # re-analysis / re-plot only, no bank, no training
    python scripts/phase8_tauwide.py --tau-hi 4.0 --skip-train

Artefacts (outputs/): phase8_npe_tauhi<tag>_* per run -- the posterior parquet
is picked up automatically by phase5_compare.py -- plus phase8_tau_prior.{csv,
md,png} from --summarise.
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
from npe_oddrin import tauwide as tw
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, resolve_sim_device
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

# The U(0, 2) reference points every panel is read against (PHASE_LOG Phase 7).
BASELINE = {
    "base": {"model": "npe_subnat", "parquet": "phase2_npe_subnat_posterior.parquet",
             "tau": 1.758, "sigma": 0.492, "sd_total": 0.990, "p_top": 0.509},
    "t": {"model": "npe_student", "parquet": "phase2_npe_student_posterior.parquet",
          "tau": 1.676, "sigma": 0.468, "sd_total": 0.904, "p_top": 0.429},
}
ABC_TAU, ABC_SIGMA, ABC_SD_TOTAL = 0.921, 0.772, 1.041

# Minimum 1 - sd_post/sd_prior on tau before any verdict is printed. npe_subnat
# reaches 0.657 (sd 0.198 against U(0,2)'s 0.577) and even ABC-SMC, which
# "barely learns tau", reaches 0.253 -- so anything under 0.25 is a flow that
# has not learned the parameter, not an answer about it.
MIN_CONTRACTION = 0.25


def summarise_draws(post, tau_hi):
    """The three numbers the experiment turns on (see tauwide.__doc__)."""
    tau, sig = post[:, 1].numpy(), post[:, 0].numpy()
    mode, _, _ = tw.kde_mode(tau, 0.0, tau_hi)
    sd_total = sig * np.sqrt(1 + tau ** 2)
    # Distance from the prior, checked BEFORE any claim about tau. A posterior
    # that has not moved off U(0, tau_hi) has mean ~ tau_hi/2 and mass on both
    # sides of it -- which reads exactly like "tau settled below the bound".
    # PHASE_LOG Phase 7 records the whole GBI family reproducing the prior to
    # two decimals and being mistaken for agreement with ABC-SMC; don't repeat
    # it. Prior sd of U(0, h) is h/sqrt(12).
    prior_sd = tau_hi / np.sqrt(12.0)
    return {
        "tau_mean": float(tau.mean()), "tau_sd": float(tau.std()),
        "tau_mode": mode,
        "tau_contraction": float(1.0 - tau.std() / prior_sd),
        "tau_q05": float(np.quantile(tau, 0.05)),
        "tau_q95": float(np.quantile(tau, 0.95)),
        # mass in the top decile of the NEW prior -- the scale-free version of
        # P(tau > 1.8), directly comparable across tau_hi
        "p_tau_top_decile": float((tau > 0.9 * tau_hi).mean()),
        "p_tau_above_1p8": float((tau > 1.8).mean()),
        "sigma_mean": float(sig.mean()), "sigma_sd": float(sig.std()),
        "sd_total": float(sd_total.mean()), "sd_total_sd": float(sd_total.std()),
        "local_share": float((tau ** 2 / (1 + tau ** 2)).mean()),
    }


def verdict(s, tau_hi, variant):
    """Print the sponge-vs-genuine-mode call in the terms set out up front."""
    b = BASELINE[variant]
    chasing = s["tau_mode"] > 0.9 * tau_hi or s["p_tau_top_decile"] > 0.25
    inflated = s["sd_total"] > 1.25
    learned = s["tau_contraction"] >= MIN_CONTRACTION
    print("\n" + "=" * 72)
    print(f"tau ~ U(0, {tau_hi})   baseline {b['model']} at U(0, 2)")
    print(f"  tau  mode {s['tau_mode']:.3f}  mean {s['tau_mean']:.3f} "
          f"+- {s['tau_sd']:.3f}   90% CI [{s['tau_q05']:.3f}, {s['tau_q95']:.3f}]"
          f"      (baseline mean {b['tau']:.3f}, ABC-SMC {ABC_TAU:.3f})")
    print(f"  P(tau > 0.9*bound) {s['p_tau_top_decile']:.3f}   "
          f"(baseline P(tau > 1.8) = {b['p_top']:.3f})")
    print(f"  sigma {s['sigma_mean']:.3f}   sd_total {s['sd_total']:.3f}"
          f"      (baseline {b['sd_total']:.3f}, ABC-SMC {ABC_SD_TOTAL:.3f}; "
          f"conserved at ~1.0 across every method so far)")
    print(f"  tau contraction vs its OWN prior {s['tau_contraction']:.3f}  "
          f"(npe_subnat 0.657, ABC-SMC 0.253)")
    if not learned:
        print(f"  => NO VERDICT. tau contracted only {s['tau_contraction']:.3f} "
              f"(< {MIN_CONTRACTION}), i.e. this posterior is barely off "
              f"U(0, {tau_hi}). A near-prior tau has mean ~{tau_hi/2:.1f} with "
              "mass on both sides, which mimics 'settled below the bound' -- so "
              "the experiment says nothing until the flow has actually learned "
              "tau. Check the bank size and best_val before rerunning.")
        print("=" * 72 + "\n", flush=True)
        return {"chasing_bound": bool(chasing), "sd_total_inflated": bool(inflated),
                "tau_learned": False}
    if chasing and inflated:
        print("  => SPONGE. tau followed the bound AND the total latent sd grew: "
              "tau is buying variance it could not previously afford, i.e. it is "
              "absorbing misspecification. The bound was masking that.")
    elif chasing:
        print("  => tau followed the bound but sd_total did NOT inflate -- the "
              "sigma/tau split moved without more total noise. Check the "
              "(sigma, tau) panel: this is the ridge, not a new answer.")
    else:
        print("  => GENUINE MODE. tau settled below the new bound with interior "
              "mass on both sides, so U(0, 2) was not the binding constraint "
              "and 'railing' overstates it. The polygon data really does want a "
              f"local variance share near {s['local_share']:.2f}.")
    print("=" * 72 + "\n", flush=True)
    return {"chasing_bound": bool(chasing), "sd_total_inflated": bool(inflated),
            "tau_learned": True}


def run_one(args):
    variant, tau_hi = args.variant, args.tau_hi
    name = args.name or tw.model_name(tau_hi, variant, args.seed)
    device = resolve_sim_device(args.device)
    bdir = tw.bank_dir(tau_hi, variant)
    dim = tw.dim(variant)
    bounds = tw.wide_bounds(tau_hi, variant)
    names = tw.param_names(variant)
    print(f"tau ~ U(0, {tau_hi})  variant={variant}  seed={args.seed}  "
          f"name={name}\ndevice={device}  bank_dir={bdir}  dim={dim}", flush=True)
    if abs(tau_hi - tw.TAU_HI_BASE) < 1e-9:
        print("NOTE: tau_hi = 2.0 reproduces the existing prior exactly, so this "
              "run is a pipeline control and should land on "
              f"{BASELINE[variant]['model']}.", flush=True)

    # Setup gives events, masks and the observation; the prior, bounds and
    # transform are the only things Phase 8 changes. The simulator itself is
    # untouched by tau_hi -- tau is just a scale on the local field -- so it is
    # rebuilt only to put it on the requested device.
    setup = Setup(variant, load_bank=False)
    sim_cls = StudentTSimulator if variant == "t" else MortalitySimulator
    setup.sim = sim_cls(setup.events, device=device)
    setup.prior = tw.prior(tau_hi, variant)
    setup.bounds = bounds
    setup.param_names = names
    setup.transform = ParamTransform(dim, bounds)

    train_min = float("nan")
    if args.skip_train:
        model = load_model(setup.events, name)
        ck = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)
        n_bank = int(ck.get("meta", {}).get("n_sims", 0))
        ck_hi = ck.get("meta", {}).get("tau_hi")
        if ck_hi is not None and abs(ck_hi - tau_hi) > 1e-9:
            raise SystemExit(f"cache/{name}.pt was trained at tau_hi={ck_hi}, "
                             f"not {tau_hi}")
        hist = None
        print(f"loaded cache/{name}.pt ({n_bank} sims)", flush=True)
    else:
        batch = args.batch or (1024 if device.type == "cuda" else 64)
        t0 = time.time()
        simbank.build(args.bank_target, setup.events, batch=batch,
                      sim=setup.sim, prior=setup.prior, bank_dir=bdir,
                      seed0=tw.seed0(variant))
        bank = simbank.load(args.max_sims, bank_dir=bdir)
        n_bank = bank["theta"].shape[0]
        print(f"bank: {n_bank} sims ({(time.time()-t0)/60:.1f} min this run)",
              flush=True)
        # Sanity: the bank must actually contain the new tau range, otherwise a
        # stale directory is being reused and the whole run is a no-op.
        tmax = float(bank["theta"][:, 1].max())
        if tmax < 0.95 * tau_hi:
            raise SystemExit(
                f"bank {bdir.name} has max tau {tmax:.3f} but tau_hi = {tau_hi}"
                " -- it was built under a different prior. Delete it and rebuild.")

        model = NPEModel(setup.events, subset="Train", use_poly=True, dim=dim,
                         transform=setup.transform)
        t0 = time.time()
        hist = train_npe(model, bank["theta"],
                         bank["poly"][:, setup.poly_is_train].contiguous(),
                         bank["total"][:, setup.train_ev_mask].contiguous(),
                         max_epochs=args.epochs, patience=args.patience,
                         seed=args.seed)
        train_min = (time.time() - t0) / 60
        print(f"training done in {train_min:.1f} min, "
              f"best val {hist['best_val']:.4f}", flush=True)
        save_model(model, name, meta={"n_sims": n_bank, "tau_hi": tau_hi,
                                      "variant": variant, "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "train_minutes": train_min})
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase8_{name}_loss.png", dpi=130)
        plt.close(fig)

    torch.manual_seed(args.seed + 888)
    setup.sim.reset_rng_buffers()
    post = model.sample(args.post_samples, setup.poly_x_o, setup.event_x_o)

    s = summarise_draws(post, tau_hi)
    v = verdict(s, tau_hi, variant)
    tau_panel(name, post, tau_hi, variant)

    b = BASELINE[variant]
    extra = [
        f"tau ~ U(0, {tau_hi}) -- ONLY the tau bound differs from "
        f"{b['model']}; bank {bdir.name}",
        f"tau mode {s['tau_mode']:.3f}, mean {s['tau_mean']:.3f} "
        f"+- {s['tau_sd']:.3f}, 90% CI [{s['tau_q05']:.3f}, {s['tau_q95']:.3f}]",
        f"P(tau > 0.9*bound) = {s['p_tau_top_decile']:.3f}, "
        f"P(tau > 1.8) = {s['p_tau_above_1p8']:.3f}",
        f"sigma {s['sigma_mean']:.3f} +- {s['sigma_sd']:.3f}, "
        f"sd_total = {s['sd_total']:.3f}, local share = {s['local_share']:.3f}",
        f"reference: {b['model']} (U(0,2)) tau {b['tau']:.3f} P(>1.8) "
        f"{b['p_top']:.3f} sd_total {b['sd_total']:.3f}; "
        f"ABC-SMC tau {ABC_TAU:.3f} sd_total {ABC_SD_TOTAL:.3f}",
    ]
    m = finalize(name, post, setup, sim=setup.sim, param_names=names,
                 header=f"bank {n_bank}, train {train_min:.1f} min, "
                        f"tau_hi {tau_hi}, variant {variant}, seed {args.seed}",
                 extra_lines=extra, plot_posterior=True, phase="8")

    (OUTPUT_DIR / f"phase8_{name}_meta.json").write_text(json.dumps({
        "name": name, "tau_hi": tau_hi, "variant": variant, "seed": args.seed,
        "n_sims": n_bank, "train_minutes": train_min,
        "best_val": (hist or {}).get("best_val"),
        **s, **v, "test_metrics": m,
    }, indent=2))
    print(f"\nwrote outputs/phase8_{name}_*")


def _baseline_draws(variant):
    """U(0,2) posterior draws for the nested baseline, if the parquet is here."""
    f = OUTPUT_DIR / BASELINE[variant]["parquet"]
    if not f.exists():
        return None
    return np.stack(pd.read_parquet(f)["tensor"].to_numpy())


def _abc_draws():
    try:
        from phase3_eval import load_abcsmc_posterior
        theta, _ = load_abcsmc_posterior(4000)
        return np.asarray(theta)
    except Exception as e:                       # not on the pod, no archive
        print(f"(ABC-SMC overlay unavailable: {e})")
        return None


def tau_panel(name, post, tau_hi, variant):
    """The money figure: does tau chase the bound, and does sd_total inflate?"""
    A = post.numpy()
    tau, sig = A[:, 1], A[:, 0]
    base, abc = _baseline_draws(variant), _abc_draws()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    _, g, d = tw.kde_mode(tau, 0.0, tau_hi)
    ax.plot(g, d / d.max(), lw=2, color="tab:blue", label=f"tau ~ U(0, {tau_hi})")
    if base is not None:
        _, gb, db = tw.kde_mode(base[:, 1], 0.0, tw.TAU_HI_BASE)
        ax.plot(gb, db / db.max(), lw=2, color="tab:orange",
                label=f"{BASELINE[variant]['model']}  U(0, 2)")
    if abc is not None:
        _, ga, da = tw.kde_mode(abc[:, 1], 0.0, tw.TAU_HI_BASE)
        ax.plot(ga, da / da.max(), lw=2, ls="--", color="tab:green",
                label="ABC-SMC")
    for x, c in ((tw.TAU_HI_BASE, "tab:orange"), (tau_hi, "tab:blue")):
        ax.axvline(x, ls=":", lw=1.5, color=c)
    ax.axvspan(0.9 * tau_hi, tau_hi, color="tab:blue", alpha=0.08)
    ax.set_xlabel("tau"); ax.set_ylabel("density (scaled)")
    ax.set_title("tau: does the posterior follow the bound?\n"
                 "shaded = top decile of the new prior", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    sd = sig * np.sqrt(1 + tau ** 2)
    ax.hist(sd, bins=50, density=True, alpha=0.7, color="tab:blue",
            label=f"U(0, {tau_hi})")
    if base is not None:
        ax.hist(base[:, 0] * np.sqrt(1 + base[:, 1] ** 2), bins=50, density=True,
                alpha=0.5, color="tab:orange",
                label=BASELINE[variant]["model"])
    ax.axvline(ABC_SD_TOTAL, ls="--", color="tab:green", label="ABC-SMC")
    ax.set_xlabel("sigma * sqrt(1 + tau^2)")
    ax.set_title("total latent sd -- conserved at ~1.0 by every method so far.\n"
                 "Inflation here is the sponge signature.", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.plot(tau, sig, ".", ms=2, alpha=0.25, color="tab:blue",
            label=f"U(0, {tau_hi})")
    if base is not None:
        ax.plot(base[:, 1], base[:, 0], ".", ms=2, alpha=0.25, color="tab:orange",
                label=BASELINE[variant]["model"])
    t = np.linspace(0.05, tau_hi, 200)
    for c, lab in ((1.0, "sd_total = 1.0"), (1.4, "1.4")):
        ax.plot(t, c / np.sqrt(1 + t ** 2), "k-", lw=1, alpha=0.6)
        ax.annotate(lab, (t[-1], c / np.sqrt(1 + t[-1] ** 2)), fontsize=6)
    ax.plot([ABC_TAU], [ABC_SIGMA], "*", ms=14, color="tab:green",
            label="ABC-SMC mean")
    ax.axvline(tw.TAU_HI_BASE, ls=":", lw=1.5, color="tab:orange")
    ax.set_xlabel("tau"); ax.set_ylabel("sigma")
    ax.set_title("the (sigma, tau) ridge -- movement ALONG a black contour is a "
                 "re-split,\nmovement ACROSS it is new latent variance", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    share = tau ** 2 / (1 + tau ** 2)
    ax.hist(share, bins=50, density=True, alpha=0.7, color="tab:blue",
            label=f"U(0, {tau_hi})")
    if base is not None:
        bs = base[:, 1] ** 2 / (1 + base[:, 1] ** 2)
        ax.hist(bs, bins=50, density=True, alpha=0.5, color="tab:orange",
                label=BASELINE[variant]["model"])
    ax.axvline(0.425, ls="--", color="tab:green", label="ABC-SMC 0.425")
    ax.axvline(tw.TAU_HI_BASE ** 2 / (1 + tw.TAU_HI_BASE ** 2), ls=":",
               color="tab:orange", label="ceiling under U(0,2) = 0.80")
    ax.set_xlabel("tau^2 / (1 + tau^2)")
    ax.set_title("local variance share -- U(0,2) caps this at 0.80", fontsize=9)
    ax.legend(fontsize=7)

    fig.suptitle(f"{name}: tau prior widened to U(0, {tau_hi}); "
                 "everything else identical")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase8_{name}_tau.png", dpi=150)
    plt.close(fig)


def summarise(args):
    rows = []
    for f in sorted(OUTPUT_DIR.glob("phase8_npe_tauhi*_meta.json")):
        d = json.loads(f.read_text())
        rows.append({k: d.get(k) for k in (
            "name", "tau_hi", "variant", "seed", "n_sims", "tau_mode",
            "tau_mean", "tau_sd", "p_tau_top_decile", "p_tau_above_1p8",
            "sigma_mean", "sd_total", "local_share", "chasing_bound",
            "sd_total_inflated", "best_val")}
            | {k: v for k, v in (d.get("test_metrics") or {}).items()
               if k in ("ev_crps", "ev_resid_big", "poly_crps",
                        "poly_resid_big")})
    for variant, b in BASELINE.items():         # the U(0,2) rows, for context
        draws = _baseline_draws(variant)
        if draws is None:
            continue
        s = summarise_draws(torch.from_numpy(draws), tw.TAU_HI_BASE)
        rows.append({"name": b["model"], "tau_hi": tw.TAU_HI_BASE,
                     "variant": variant, "seed": 0, **s})
    if not rows:
        raise SystemExit("no phase8_npe_tauhi*_meta.json found -- run "
                         "`--tau-hi 4.0` first (see --help)")
    df = pd.DataFrame(rows).sort_values(["variant", "tau_hi", "seed"])
    df.to_csv(OUTPUT_DIR / "phase8_tau_prior.csv", index=False)
    cols = [c for c in ("name", "tau_hi", "variant", "tau_mode", "tau_mean",
                        "tau_sd", "p_tau_top_decile", "sigma_mean", "sd_total",
                        "local_share", "poly_crps", "poly_resid_big")
            if c in df]
    try:
        table = df[cols].to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        table = df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}")
    with open(OUTPUT_DIR / "phase8_tau_prior.md", "w") as fh:
        fh.write("# tau prior sensitivity\n\n"
                 "Only tau's upper bound differs between rows. `tau_mode` is a "
                 "reflected-KDE mode, not the mean -- when the mode sits at a "
                 "bound the mean is pulled inward and understates the push. "
                 "`sd_total` is conserved at ~1.0 by every method fitted so far "
                 "(ABC-SMC 1.041); inflation is the sponge signature.\n\n")
        fh.write(table + "\n")
    print(table)
    print("\nwrote outputs/phase8_tau_prior.{csv,md}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau-hi", type=float, default=None,
                    help=f"upper bound of the tau prior (default "
                         f"{tw.TAU_HI_DEFAULT}; {tw.TAU_HI_BASE} reproduces the "
                         f"existing model and is the pipeline control)")
    ap.add_argument("--variant", choices=["base", "t"], default="base",
                    help="'base' = 12-param Gaussian (nested with npe_subnat); "
                         "'t' = 13-param Student-t (nested with npe_student)")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if args.summarise:
        summarise(args)
    elif args.tau_hi is not None:
        run_one(args)
    else:
        ap.error("give --tau-hi <value> or --summarise")


if __name__ == "__main__":
    main()
