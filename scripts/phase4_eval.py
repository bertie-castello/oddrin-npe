"""Phase 4 -- score the multivariate NPE: CRPS, coverage, bias, calibration.

phase4_train.py writes residual/coverage blocks but no CRPS; this is the
scoring script, and it answers two different questions:

  A. "Is the multivariate model better AT MORTALITY than the univariate ones?"
     -> the mortality channel is scored on EXACTLY phase3_eval.py's masks (all
     test mortality polygons and all test event totals, empty polygons
     included). The resulting row is directly comparable to the 17-model table
     in PHASE_LOG; scoring on the `usable` subset instead would silently
     change the denominator and make npe_multi look better for free.

  B. "How does the joint model do on the new channels?" -> per-impact CRPS /
     coverage / bias on the `usable` columns, where the simulator can actually
     produce a value.

Also compares all 19 parameters against the ABC-SMC posterior. The univariate
runs could only compare 12; with the joint model the parameter vectors finally
line up one-to-one (ABC_IDX_19 below is just Model$skeleton order).

Runs on CPU in a couple of minutes -- pull the posterior parquet back from the
pod and run it locally, where the 62 MB ABC-SMC archive lives.

Usage:
    python scripts/phase4_eval.py --name npe_multi
    python scripts/phase4_eval.py --name npe_multi --no-abc     # skip ABC-SMC
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import crps_ensemble, pred_plot, randomized_pit
from npe_oddrin.config import (ABCSMC_FILE, LOG_OFFSET, MULTI_PARAM_NAMES,
                               MULTI_T_PARAM_NAMES, N_PARAMS_MULTI,
                               N_PARAMS_MULTI_T, OUTPUT_DIR)
from npe_oddrin.data import (IMPACT_TYPES, load_events_cached,
                             load_multi_impacts_cached, multi_event_totals,
                             multi_observed_vectors, observed_vectors)
from npe_oddrin.multisim import (MultiImpactSimulator,
                                 MultiStudentTSimulator)

# our 19-param order -> ABC-SMC archive columns (Model$skeleton order):
# [sigma, tau, mu, kappa, 5 covariate betas, night, first, night x first,
#  sigma_disp, sigma_bd, rho, mu_disp, kappa_disp, mu_bd, kappa_bd]
ABC_IDX_19 = [7, 6, 2, 3, 11, 12, 13, 14, 15, 17, 16, 18, 8, 9, 10, 0, 1, 4, 5]


def eval_predictive(y, pred, mask):
    """Identical metric set to phase3_eval.eval_predictive, so rows compare."""
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > np.log(100 + LOG_OFFSET)
    out = {"n": int(mask.sum()),
           "crps": crps_ensemble(yv, p).mean(),
           "cov50": ((q >= 0.25) & (q <= 0.75)).mean(),
           "cov90": ((q >= 0.05) & (q <= 0.95)).mean(),
           "cov95": ((q >= 0.025) & (q <= 0.975)).mean(),
           "resid_mean": (yv - med).mean()}
    if big.any():
        out["n_big"] = int(big.sum())
        out["resid_big"] = (yv - med)[big].mean()
        out["frac_above_big"] = ((yv - med) > 0)[big].mean()
    return out


def load_abcsmc(n=1000, seed=0):
    import rdata
    conv = rdata.conversion.convert(rdata.parser.parse_file(str(ABCSMC_FILE)))
    ess = conv["essstore"]
    last = int(np.where(~np.isnan(ess))[0].max())
    om = conv["Omega_sample_phys"][:, :, last]
    w = conv["W"][:, last]
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(w), size=n, replace=True, p=w)
    return torch.tensor(om[idx][:, ABC_IDX_19], dtype=torch.float32), last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_multi")
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--no-abc", action="store_true")
    ap.add_argument("--compare", nargs="*",
                    default=["npe_subnat", "npe_student"],
                    help="univariate models (phase2_<name>_posterior.parquet) "
                         "to score on the SAME mortality masks. Default pairs "
                         "the like-for-like control (npe_subnat: Gaussian "
                         "errors, mortality-only conditioning) with the "
                         "univariate champion (npe_student).")
    args = ap.parse_args()

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    obs = multi_observed_vectors(multi)
    log_tot_obs, avail = multi_event_totals(events, multi)
    train_ev = torch.tensor([e.flag == "Train" for e in events])

    posteriors = {}
    f = OUTPUT_DIR / f"phase4_{args.name}_posterior.parquet"
    if not f.exists():
        sys.exit(f"missing {f} -- run phase4_train.py first")
    arr = np.array(pd.read_parquet(f)["tensor"].tolist(), dtype=np.float32)
    assert arr.shape[1] in (N_PARAMS_MULTI, N_PARAMS_MULTI_T), \
        f"expected 19 or 20 params, got {arr.shape[1]}"
    is_t = arr.shape[1] == N_PARAMS_MULTI_T
    PARAM_NAMES = MULTI_T_PARAM_NAMES if is_t else MULTI_PARAM_NAMES
    # the Student-t joint posterior must be pushed through its OWN error model
    sim = (MultiStudentTSimulator if is_t else MultiImpactSimulator)(events, multi)
    posteriors[args.name] = torch.tensor(arr)
    if not args.no_abc:
        theta_abc, step = load_abcsmc(args.n_pred)
        if is_t:
            # ABC-SMC has no nu; score it at nu=30, the ~Gaussian end of the
            # prior, so its row stays the Gaussian-error reference it has
            # always been rather than silently acquiring heavy tails.
            theta_abc = torch.cat(
                [theta_abc, torch.full((len(theta_abc), 1), 30.0)], dim=1)
        posteriors["ABC-SMC"] = theta_abc
        print(f"ABC-SMC posterior loaded (step {step})")

    # --- masks --------------------------------------------------------------
    # (A) mortality on phase3's footing: ALL test mortality polygons/events
    _, log_poly_uni, _, _, _, train_poly_uni = observed_vectors(events)
    mort_cols = (obs["impact_index"] == 0).numpy()
    test_poly_uni = ~train_poly_uni.numpy()
    test_ev = ~train_ev.numpy()

    rows_a, rows_b = [], []
    preds = {}
    for name, theta in posteriors.items():
        torch.manual_seed(99)
        pred = sim.simulate(theta[: args.n_pred], subset="All")
        pp, pt = pred["poly"].numpy(), pred["total"].numpy()
        preds[name] = (pp, pt)

        # (A) directly comparable to the univariate table
        r_ev = eval_predictive(log_tot_obs[:, 0].numpy(), pt[:, :, 0], test_ev)
        r_pl = eval_predictive(log_poly_uni.numpy(), pp[:, mort_cols],
                               test_poly_uni)
        rows_a.append({"model": name, "conditioning": "joint",
                       **{f"ev_{k}": v for k, v in r_ev.items()},
                       **{f"poly_{k}": v for k, v in r_pl.items()}})
        print(f"{name}: [mortality, phase3 masks] test-event CRPS {r_ev['crps']:.4f} "
              f"cov90 {r_ev['cov90']:.2f} | test-poly CRPS {r_pl['crps']:.4f} "
              f"cov90 {r_pl['cov90']:.2f} resid_big {r_pl.get('resid_big', np.nan):+.2f}")

        # (B) all three channels, usable columns only
        for k, ty in enumerate(IMPACT_TYPES):
            base = ((obs["impact_index"] == k) & obs["usable"]).numpy()
            m = base & ~obs["train"].numpy()
            if m.any():
                rows_b.append({"model": name, "impact": ty, "level": "polygon",
                               **eval_predictive(obs["log_obs"].numpy(), pp, m)})
            me = avail[:, k].numpy() & test_ev
            if me.any():
                rows_b.append({"model": name, "impact": ty, "level": "event",
                               **eval_predictive(log_tot_obs[:, k].numpy(),
                                                 pt[:, :, k], me)})

    # --- univariate models on the SAME mortality masks ----------------------
    # Each is scored with its own error model, exactly as phase3_eval does, so
    # the only thing that differs from the rows above is the model itself.
    if args.compare:
        from phase3_eval import pick_sim, simulator_registry
        registry = simulator_registry(events)
        for name in args.compare:
            fu = OUTPUT_DIR / f"phase2_{name}_posterior.parquet"
            if not fu.exists():
                print(f"! missing {fu}, skipping {name}")
                continue
            th = torch.tensor(np.array(pd.read_parquet(fu)["tensor"].tolist(),
                                       dtype=np.float32))
            own_sim, dim = pick_sim(registry, name)
            torch.manual_seed(99)
            pu = own_sim.simulate(th[: args.n_pred, :dim], subset="All")
            r_ev = eval_predictive(log_tot_obs[:, 0].numpy(),
                                   pu["total"].numpy(), test_ev)
            r_pl = eval_predictive(log_poly_uni.numpy(), pu["poly"].numpy(),
                                   test_poly_uni)
            rows_a.append({"model": name, "conditioning": "mortality-only",
                           **{f"ev_{k}": v for k, v in r_ev.items()},
                           **{f"poly_{k}": v for k, v in r_pl.items()}})
            print(f"{name}: [mortality, phase3 masks] test-event CRPS "
                  f"{r_ev['crps']:.4f} cov90 {r_ev['cov90']:.2f} | test-poly "
                  f"CRPS {r_pl['crps']:.4f} cov90 {r_pl['cov90']:.2f} "
                  f"resid_big {r_pl.get('resid_big', np.nan):+.2f}")

    df_a = pd.DataFrame(rows_a)
    df_b = pd.DataFrame(rows_b)
    df_a.to_csv(OUTPUT_DIR / f"phase4_{args.name}_metrics_mortality.csv", index=False)
    df_b.to_csv(OUTPUT_DIR / f"phase4_{args.name}_metrics_byimpact.csv", index=False)

    # --- calibration: PIT histograms per impact -----------------------------
    pp, pt = preds[args.name]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for k, ty in enumerate(IMPACT_TYPES):
        m = (((obs["impact_index"] == k) & obs["usable"]).numpy()
             & ~obs["train"].numpy())
        if m.any():
            q = randomized_pit(obs["log_obs"].numpy()[m], pp[:, m])
            axes[0, k].hist(q, bins=20, range=(0, 1), density=True,
                            color="tab:blue", alpha=0.75)
            axes[0, k].axhline(1.0, color="k", ls="--", lw=1)
            axes[0, k].set_title(f"{ty} polygons (test, n={int(m.sum())})", fontsize=9)
        me = avail[:, k].numpy() & test_ev
        if me.any():
            q = randomized_pit(log_tot_obs[:, k].numpy()[me], pt[:, :, k][:, me])
            axes[1, k].hist(q, bins=20, range=(0, 1), density=True,
                            color="tab:green", alpha=0.75)
            axes[1, k].axhline(1.0, color="k", ls="--", lw=1)
            axes[1, k].set_title(f"{ty} event totals (test, n={int(me.sum())})",
                                 fontsize=9)
    fig.suptitle(f"{args.name}: randomised-PIT rank histograms "
                 "(flat = calibrated; left-skew = underprediction)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{args.name}_pit.png", dpi=140)
    plt.close(fig)

    # --- predictive scatter per impact --------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for k, ty in enumerate(IMPACT_TYPES):
        m = ((obs["impact_index"] == k) & obs["usable"]).numpy()
        pred_plot(axes[k], obs["log_obs"].numpy()[m], pp[:, m],
                  obs["train"].numpy()[m], f"{args.name} -- {ty}")
        axes[k].set_xlabel(f"Observed {ty}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{args.name}_predcheck_eval.png", dpi=140)
    plt.close(fig)

    # --- all 19 posterior marginals vs ABC-SMC ------------------------------
    fig, axes = plt.subplots(4, 5, figsize=(17, 10))
    for k, ax in enumerate(axes.ravel()):
        if k >= len(PARAM_NAMES):
            ax.axis("off"); continue
        for name, theta in posteriors.items():
            ax.hist(theta[:, k].numpy(), bins=40, density=True, alpha=0.45,
                    label=name)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Posterior marginals: all 19 parameters, NPE vs ABC-SMC")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{args.name}_posteriors_vs_abc.png", dpi=140)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase4_{args.name}_summary.txt", "w") as fh:
        fh.write("A. MORTALITY on phase3_eval masks (comparable to the "
                 "univariate 17-model table)\n")
        fh.write(df_a.to_string(index=False) + "\n")
        fh.write("\nThe controlled contrast for 'does joint conditioning help "
                 "mortality?' is npe_multi vs npe_subnat: both Gaussian "
                 "errors, differing only in the joint model + joint "
                 "conditioning. npe_student additionally changes the error "
                 "law, so multi-vs-student confounds two changes -- the "
                 "like-for-like partner for it is the Student-t multivariate "
                 "model.\n\n")
        fh.write("B. ALL IMPACTS, usable test columns\n")
        fh.write(df_b.to_string(index=False) + "\n\n")
        if not args.no_abc:
            fh.write("Posterior means, all 19 parameters:\n")
            for k, pn in enumerate(PARAM_NAMES):
                line = f"  {pn:22s}"
                for name, theta in posteriors.items():
                    line += (f"  {name} {theta[:, k].mean():+.3f}"
                             f" (sd {theta[:, k].std():.3f})")
                fh.write(line + "\n")
    print("\n" + df_b.to_string(index=False))
    print(f"\nsaved phase4 evaluation under name {args.name}")


if __name__ == "__main__":
    main()
