"""Phase 7b -- profile the GRF range: which fixed rho_h predicts held out best?

Phase 7 put the field's spatial scale into theta and found it unidentified (see
npe_oddrin/rhoprofile.py for the numbers). This asks the answerable version of
the same question: fix rho, fit the ordinary 12-parameter model, and compare the
rungs out of sample on the 57 test events.

    rho_h in {0.05, 0.15, 0.40, 1.00} degrees

rho = 1.00 reuses the existing bank and must reproduce npe_subnat -- it is the
control on the whole pipeline, not a result.

Usage:
    # one rung (builds its bank if absent, trains, evaluates)
    python scripts/phase7_rhoprofile.py --rho 0.15
    python scripts/phase7_rhoprofile.py --rho 0.15 --variant t --seed 1

    # collect every rung found on disk into the profile table + figure
    python scripts/phase7_rhoprofile.py --summarise

    # re-analysis only, no bank, no training
    python scripts/phase7_rhoprofile.py --rho 0.15 --skip-train

Artefacts (outputs/): phase7_npe_rho<tag>_* per rung -- the posterior parquet is
picked up automatically by phase5_compare.py -- plus phase7_rho_profile.{csv,md,
png} from --summarise.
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

from _phase5 import VARIANTS, Setup, finalize
from npe_oddrin import rhoprofile as rp
from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, RHO_H, resolve_sim_device
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe

# Measured on the 1078 non-empty polygons (scripts/phase7_grf_check.py).
POLY_SCALE_AREA, POLY_SCALE_BBOX = 0.241, 0.691
CELL_SCALE = 2.5 / 60.0


def build_sim(variant, events, rho, device, beta=None):
    """The variant's simulator at a specified range law."""
    kw = {"rho": rho, "device": device}
    if variant in rp.MAG_VARIANTS:
        kw["beta"] = beta
    return VARIANTS[variant][0](events, **kw)


def run_one(args):
    variant = args.variant
    rho = args.rho
    is_mag = variant in rp.MAG_VARIANTS
    beta = args.beta if is_mag else None
    name = args.name or rp.model_name(rho, variant, args.seed, beta)
    device = resolve_sim_device(args.device)
    bdir = rp.bank_dir(rho, variant, beta)
    dim = VARIANTS[variant][3]
    print(f"rho{'_0' if is_mag else ''}={rho} "
          + (f"beta={beta} " if is_mag else "")
          + f"variant={variant} seed={args.seed} name={name}\n"
          f"device={device}  bank_dir={bdir}"
          + ("  (the existing thesis-value bank -- reused, not rebuilt)"
             if not is_mag and abs(rho - RHO_H) < 1e-9 else ""), flush=True)

    setup = Setup(variant, load_bank=False)
    setup.sim = build_sim(variant, setup.events, rho, device, beta)
    rho_sum = setup.sim.rho_summary() if is_mag else None
    if rho_sum:
        print(f"realised rho_e across 170 events: min {rho_sum['rho_min']:.3f} "
              f"median {rho_sum['rho_med']:.3f} max {rho_sum['rho_max']:.3f} deg "
              f"({rho_sum['n_capped']} capped, {rho_sum['n_floored']} floored)",
              flush=True)

    train_min = float("nan")
    if args.skip_train:
        model = load_model(setup.events, name)
        ck = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)
        n_bank = int(ck.get("meta", {}).get("n_sims", 0))
        ck_rho = ck.get("meta", {}).get("rho")
        ck_beta = ck.get("meta", {}).get("beta")
        if ck_rho is not None and abs(ck_rho - rho) > 1e-9:
            raise SystemExit(f"cache/{name}.pt was trained at rho={ck_rho}, "
                             f"not {rho}")
        if is_mag and ck_beta is not None and abs(ck_beta - beta) > 1e-9:
            raise SystemExit(f"cache/{name}.pt was trained at beta={ck_beta}, "
                             f"not {beta}")
        hist = None
        print(f"loaded cache/{name}.pt ({n_bank} sims)", flush=True)
    else:
        batch = args.batch or (1024 if device.type == "cuda" else 64)
        t0 = time.time()
        simbank.build(args.bank_target, setup.events, batch=batch,
                      sim=setup.sim, prior=setup.prior, bank_dir=bdir,
                      seed0=rp.seed0(variant))
        bank = simbank.load(args.max_sims, bank_dir=bdir)
        n_bank = bank["theta"].shape[0]
        print(f"bank: {n_bank} sims ({(time.time()-t0)/60:.1f} min this run)",
              flush=True)

        torch.manual_seed(args.seed)
        model = NPEModel(setup.events, subset="Train", use_poly=True, dim=dim,
                         transform=ParamTransform(dim, setup.bounds))
        t0 = time.time()
        hist = train_npe(model, bank["theta"],
                         bank["poly"][:, setup.poly_is_train].contiguous(),
                         bank["total"][:, setup.train_ev_mask].contiguous(),
                         max_epochs=args.epochs, patience=args.patience,
                         seed=args.seed)
        train_min = (time.time() - t0) / 60
        print(f"training done in {train_min:.1f} min, "
              f"best val {hist['best_val']:.4f}", flush=True)
        save_model(model, name, meta={"n_sims": n_bank, "rho": rho,
                                      "beta": beta, "variant": variant,
                                      "seed": args.seed,
                                      "best_val": hist["best_val"],
                                      "train_minutes": train_min})
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase7_{name}_loss.png", dpi=130)
        plt.close(fig)

    torch.manual_seed(args.seed + 777)
    setup.sim.reset_rng_buffers()
    post = model.sample(args.post_samples, setup.poly_x_o, setup.event_x_o)

    tau_hi = float((post[:, 1] > 1.8).float().mean())
    sd_tot = float((post[:, 0] * torch.sqrt(1 + post[:, 1] ** 2)).mean())
    share = float((post[:, 1] ** 2 / (1 + post[:, 1] ** 2)).mean())
    extra = [
        (f"rho_e = {rho} * 10^({beta}*(Mw - 6.187)) deg, magnitude-scaled "
         f"(FIXED, not inferred); realised min/med/max "
         f"{rho_sum['rho_min']:.3f}/{rho_sum['rho_med']:.3f}/"
         f"{rho_sum['rho_max']:.3f}; bank {bdir.name}") if is_mag else
        f"rho_h = {rho} deg (FIXED, not inferred); bank {bdir.name}",
        f"tau {post[:, 1].mean():.3f} +- {post[:, 1].std():.3f}, "
        f"P(tau > 1.8) = {tau_hi:.3f}",
        f"sigma {post[:, 0].mean():.3f} +- {post[:, 0].std():.3f}, "
        f"sigma*sqrt(1+tau^2) = {sd_tot:.3f}, local variance share = {share:.3f}",
        "reference: npe_subnat (rho=1) tau 1.758 P>1.8 0.509 share 0.750; "
        "ABC-SMC tau 0.921 P>1.8 0.062 share 0.425",
    ]
    m = finalize(name, post, setup, sim=setup.sim, param_names=setup.param_names,
                 header=f"bank {n_bank}, train {train_min:.1f} min, "
                        f"rho {rho}, variant {variant}, seed {args.seed}",
                 extra_lines=extra, plot_posterior=True, phase="7")

    (OUTPUT_DIR / f"phase7_{name}_meta.json").write_text(json.dumps({
        "name": name, "rho": rho, "beta": beta, "variant": variant,
        "seed": args.seed, **({"rho_e": rho_sum} if rho_sum else {}),
        "n_sims": n_bank, "train_minutes": train_min,
        "best_val": (hist or {}).get("best_val"),
        "tau_mean": float(post[:, 1].mean()), "tau_sd": float(post[:, 1].std()),
        "sigma_mean": float(post[:, 0].mean()),
        "p_tau_above_1p8": tau_hi, "sd_total": sd_tot, "local_share": share,
        "test_metrics": m,
    }, indent=2))
    print(f"\nwrote outputs/phase7_{name}_*")


def summarise(args):
    """Collect every rung on disk -> profile table + figure."""
    rows = []
    files = sorted(set(OUTPUT_DIR.glob("phase7_npe_rho*_meta.json"))
                   | set(OUTPUT_DIR.glob("phase7_npe_magrho*_meta.json")))
    for f in files:
        d = json.loads(f.read_text())
        rows.append({
            "name": d["name"], "rho": d["rho"], "beta": d.get("beta"),
            "variant": d["variant"],
            "seed": d.get("seed", 0), "n_sims": d.get("n_sims"),
            "tau": d["tau_mean"], "tau_sd": d["tau_sd"],
            "sigma": d["sigma_mean"], "P_tau_gt_1.8": d["p_tau_above_1p8"],
            "local_share": d["local_share"], "sd_total": d["sd_total"],
            **{k: v for k, v in d["test_metrics"].items()
               if k in ("ev_crps", "ev_cov90", "ev_resid_big",
                        "poly_crps", "poly_cov90", "poly_resid_big")},
        })
    if not rows:
        raise SystemExit("no phase7_npe_rho*_meta.json found -- run some rungs "
                         "first (see --help)")
    df = pd.DataFrame(rows).sort_values(["variant", "rho", "seed"])
    df.to_csv(OUTPUT_DIR / "phase7_rho_profile.csv", index=False)

    cols = ["name", "rho", "beta", "variant", "seed", "tau", "P_tau_gt_1.8",
            "local_share", "ev_crps", "ev_resid_big", "poly_crps",
            "poly_resid_big"]
    show = df[[c for c in cols if c in df]]
    try:
        table = show.to_markdown(index=False, floatfmt=".4f")
    except ImportError:
        table = show.to_string(index=False, float_format=lambda v: f"{v:.4f}")
    with open(OUTPUT_DIR / "phase7_rho_profile.md", "w") as fh:
        fh.write("# GRF range profile — 57 test events\n\n"
                 "`rho` is FIXED per row, not inferred. rho = 1.00 is the "
                 "thesis value and reproduces `npe_subnat` — it is the control "
                 "on the pipeline, not a result. Seeds > 0 exist to measure the "
                 "training-noise floor that any rho-to-rho difference has to "
                 "beat.\n\n")
        fh.write(table + "\n")

    # --- profile figure ------------------------------------------------------
    panels = [("poly_crps", "test polygon CRPS  (lower better)", False),
              ("poly_resid_big", "observed-y>100 polygon residual (descriptive)", True),
              ("ev_crps", "test event CRPS  (lower better)", False),
              ("ev_resid_big", "observed-y>100 event residual (descriptive)", True),
              ("P_tau_gt_1.8", "P(tau > 1.8)  -- is tau still railing?", False),
              ("local_share", "tau^2/(1+tau^2)  (ceiling 0.8 at tau=2)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    for ax, (key, title, zero) in zip(axes.ravel(), panels):
        for i, var in enumerate(sorted(df.variant.unique())):
            d = df[df.variant == var]
            g = d.groupby("rho")[key]
            ax.errorbar(g.mean().index, g.mean().values,
                        yerr=g.std().fillna(0.0).values, marker="o", capsize=3,
                        color=f"tab:{['blue', 'orange'][i % 2]}",
                        label=f"variant {var}")
            if (d.seed > 0).any():        # show the individual seeds too
                ax.plot(d.rho, d[key], ".", ms=4, alpha=0.5,
                        color=f"tab:{['blue', 'orange'][i % 2]}")
        ax.set_xscale("log")
        ax.set_xlabel("rho_h (degrees, log scale)")
        ax.set_title(title, fontsize=9)
        if zero:
            ax.axhline(0, ls=":", color="grey", lw=1)
        if key == "local_share":
            ax.axhline(0.8, ls="--", color="k", lw=1)
            ax.axhline(0.425, ls="-.", color="tab:green", lw=1)
        for x, lab in ((CELL_SCALE, "cell"), (POLY_SCALE_AREA, "polygon"),
                       (POLY_SCALE_BBOX, "bbox")):
            ax.axvline(x, ls=":", color="grey", lw=1)
            ax.annotate(lab, (x, ax.get_ylim()[1]), fontsize=6, rotation=90,
                        va="top", ha="right", color="grey")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("GRF range profile — each point is a separately trained model "
                 "at a FIXED rho_h; grey lines are the measured spatial scales")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase7_rho_profile.png", dpi=150)
    plt.close(fig)

    print(table)
    print("\nwrote outputs/phase7_rho_profile.{csv,md,png}")
    ctrl = df[(df.rho == 1.0) & (df.variant == "base") & (df.seed == 0)]
    if len(ctrl):
        r = ctrl.iloc[0]
        print(f"\nCONTROL CHECK -- rho = 1.00 should reproduce npe_subnat:\n"
              f"  poly_crps {r.poly_crps:.4f} (npe_subnat 0.0594)   "
              f"poly_resid_big {r.poly_resid_big:+.3f} (1.616)   "
              f"tau {r.tau:.3f} (1.758)\n"
              f"  Large gaps here mean the ladder is measuring something "
              f"other than rho.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rho", type=float, default=None,
                    help=f"GRF range in degrees. Ladder: {rp.RHO_GRID}")
    ap.add_argument("--variant",
                    choices=["base", "t", "magrho", "magrho_t"], default="base",
                    help="'base' = 12-param Gaussian (nested with npe_subnat); "
                         "'t' = 13-param Student-t (npe_student); 'magrho' / "
                         "'magrho_t' = the same models with the range scaled by "
                         "event magnitude, rho_e = rho_0*10^(beta*(Mw-6.187)). "
                         "The mag variants add NO parameters -- rho_e is a "
                         "fixed function of the event, not of theta.")
    ap.add_argument("--beta", type=float, default=None,
                    help="magnitude-scaling exponent for the magrho variants "
                         "(default 0.5, deliberately conservative; Wells & "
                         "Coppersmith give 0.59-0.74 for rupture length)")
    ap.add_argument("--summarise", action="store_true",
                    help="collect every rung on disk into the profile")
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

    if args.variant in rp.MAG_VARIANTS and args.beta is None:
        from npe_oddrin.twoscale import BETA_RUPTURE
        args.beta = BETA_RUPTURE
    if args.summarise:
        summarise(args)
    elif args.rho is not None:
        run_one(args)
    else:
        ap.error("give --rho <value> or --summarise")


if __name__ == "__main__":
    main()
