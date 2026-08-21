"""Phase 6 (2) -- covariate-dependent contamination (npe_contamx).

`npe_contam` gave every polygon the SAME contamination probability and inferred
pi_c ~ 2%, lambda_c ~ 4.6. Phase 1 says that is the wrong shape: the spurious
counts are concentrated at low intensity and low exposure (67% of nonzero
polygons below MMI 5 sit above the theta_ref predictive's 99.5% quantile,
against 0% above MMI 7). So make the rate structured,

    logit(pi_c,j) = a0 + a1 * max_mmi_j + a2 * log_pop_j

on standardised polygon covariates, and infer (a0, a1, a2, lambda_c) jointly
with the 12 base parameters.

**The scientific test**: is the posterior for a1 concentrated below zero? That
would confirm the Phase 1 diagnosis from the inference itself -- the model
reading the real data and reporting where the incompatible counts are -- rather
than from a diagnostic plot drawn by hand.

**Cost**: none. Contamination acts on reported counts downstream of everything
the simulator does, so the whole augmented bank is produced post hoc from the
existing base bank (`robust_sim.contaminate_bank_cov`). Same trick, and same
reason, as `npe_contam`.

Validation before the real observation is touched, in this order:
  1. `--selfcheck` -- fit simulated observations with KNOWN a1 and report
     recovery (rank correlation, 90% interval coverage, sign agreement). This
     is the identifiability floor: with ~110 nonzero train polygons, a1 may
     simply not be estimable, and if it is not then any real-data answer is
     noise.
  2. NEGATIVE CONTROL -- fit an observation simulated at a1 = 0 exactly. If
     P(a1 < 0) comes back near 0.5 the design is unbiased; if it comes back
     near 1, the "a1 < 0" finding would be an artefact and the real-data run
     means nothing. Asserted, not eyeballed.
  3. Only then the real observation.

    python scripts/phase6_contamx.py --selfcheck
    python scripts/phase6_contamx.py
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
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import (CONTAMX_FEATURES, contaminate_bank_cov,
                                   contamination_features)


def fit_summary(post, k):
    col = post[:, k]
    return dict(mean=float(col.mean()), sd=float(col.std()),
                q05=float(col.quantile(0.05)), q50=float(col.quantile(0.5)),
                q95=float(col.quantile(0.95)), p_neg=float((col < 0).float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_contamx")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bank-seed", type=int, default=5)
    ap.add_argument("--sbc-obs", type=int, default=40)
    ap.add_argument("--crps-obs", type=int, default=15)
    ap.add_argument("--selfcheck", type=int, default=30,
                    help="simulated observations for the recovery check "
                         "(0 disables)")
    ap.add_argument("--skip-sbc", action="store_true")
    args = ap.parse_args()

    s = Setup(variant="contamx", max_sims=args.max_sims)
    K = len(CONTAMX_FEATURES)
    i_a0 = 12
    i_a = [13 + k for k in range(K)]
    i_lam = 13 + K
    print(f"bank: {s.n_bank} base sims, contamination applied post hoc "
          f"({s.dim} parameters)", flush=True)

    Z = contamination_features(s.events, "Train", CONTAMX_FEATURES)
    assert Z.shape[0] == s.poly_tr.shape[1], (Z.shape, s.poly_tr.shape)
    theta_extra, poly_x, event_x = contaminate_bank_cov(
        s.poly_tr, s.total_tr, s.ev_idx_tr, Z, seed=args.bank_seed)
    theta_aug = torch.cat([s.theta, theta_extra], dim=1)
    print(f"augmented bank: theta {tuple(theta_aug.shape)}; mean pi_c over "
          f"polygons {torch.sigmoid(theta_extra[:, :1] + theta_extra[:, 1:1+K] @ Z.T).mean():.4f}",
          flush=True)

    model = NPEModel(s.events, subset="Train", use_poly=True, dim=s.dim,
                     transform=s.transform)
    t0 = time.time()
    hist = train_npe(model, theta_aug, poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience,
                     seed=args.seed)
    mins = (time.time() - t0) / 60
    print(f"trained in {mins:.1f} min, best val {hist['best_val']:.4f}",
          flush=True)
    save_model(model, args.name, meta={"n_sims": s.n_bank, "seed": args.seed,
                                       "features": list(CONTAMX_FEATURES),
                                       "best_val": hist["best_val"],
                                       "train_minutes": mins})

    def sample_fn(p, t, n):
        return model.sample(n, p, t)

    # --- 1. recovery on SIMULATED observations, before the real one ---------
    recov = {}
    if args.selfcheck:
        torch.manual_seed(77)
        th = s.prior.sample(args.selfcheck)[:, :s.dim]
        poly_o, tot_o = s.simulate_train_cols(th, seed=77)
        means, cover, insign = [], [], []
        for k in range(args.selfcheck):
            post = model.sample(500, poly_o[k:k + 1], tot_o[k:k + 1])
            means.append(post.mean(0))
            lo = post.quantile(0.05, dim=0)
            hi = post.quantile(0.95, dim=0)
            cover.append(((th[k] >= lo) & (th[k] <= hi)).float())
            insign.append((post[:, i_a[0]].mean() < 0) == (th[k, i_a[0]] < 0))
        means = torch.stack(means)
        cover = torch.stack(cover).mean(0)
        from scipy.stats import spearmanr
        for nm, j in [("a0", i_a0)] + [(f"a_{f}", i_a[k])
                                       for k, f in enumerate(CONTAMX_FEATURES)] \
                     + [("lambda_c", i_lam)]:
            rho = float(spearmanr(th[:, j].numpy(), means[:, j].numpy()).statistic)
            recov[nm] = {"spearman": rho, "cov90": float(cover[j])}
            print(f"  recovery {nm:16s} spearman {rho:+.3f}  90% coverage "
                  f"{float(cover[j]):.2f}", flush=True)
        recov["a1_sign_agreement"] = float(np.mean(insign))
        print(f"  recovery a1 sign agreement {recov['a1_sign_agreement']:.2f}",
              flush=True)

        # --- 2. negative control: data generated with a1 = 0 exactly --------
        torch.manual_seed(78)
        th0 = s.prior.sample(12)[:, :s.dim]
        th0[:, i_a[0]] = 0.0
        poly0, tot0 = s.simulate_train_cols(th0, seed=78)
        p_neg0 = []
        for k in range(th0.shape[0]):
            post0 = model.sample(500, poly0[k:k + 1], tot0[k:k + 1])
            p_neg0.append(float((post0[:, i_a[0]] < 0).float().mean()))
        recov["negctrl_mean_p_a1_neg"] = float(np.mean(p_neg0))
        print(f"  negative control (truth a1 = 0): mean P(a1 < 0) = "
              f"{np.mean(p_neg0):.3f}  [0.5 = unbiased]", flush=True)
        assert 0.25 < np.mean(p_neg0) < 0.75, (
            "the a1 posterior is biased under a1 = 0, so a negative a1 on the "
            "real data would not be evidence of anything")

    c50 = c90 = c95 = float("nan")
    if not args.skip_sbc:
        c50, c90, c95 = sbc_coverage(sample_fn, s, n_obs=args.sbc_obs,
                                     n_draw=300)
    ho = heldout_crps(sample_fn, s, n_obs=args.crps_obs, n_draw=200)

    # --- 3. the real observation --------------------------------------------
    post = model.sample(args.post_samples, s.poly_x_o, s.event_x_o)
    a1 = fit_summary(post, i_a[0])
    print(f"\nREAL DATA: a_max_mmi mean {a1['mean']:+.3f} "
          f"[{a1['q05']:+.3f}, {a1['q95']:+.3f}]  P(a1 < 0) = {a1['p_neg']:.3f}",
          flush=True)

    # implied contamination probability across the intensity range, at the
    # posterior mean -- the interpretable form of the coefficients
    Z_all = contamination_features(s.events, "All", CONTAMX_FEATURES)
    pm = post.mean(0)
    p_poly = torch.sigmoid(pm[i_a0] + Z_all @ pm[i_a[0]: i_a[-1] + 1])
    from npe_oddrin.summaries import POLY_FEATURE_NAMES, all_polygon_features
    F = all_polygon_features(s.events, "All")
    mmi = F[:, POLY_FEATURE_NAMES.index("max_mmi")].numpy()
    nonempty = F[:, POLY_FEATURE_NAMES.index("is_empty")].numpy() < 0.5
    curve = []
    for lo, hi in [(0, 5), (5, 6), (6, 7), (7, 8), (8, 12)]:
        m = nonempty & (mmi >= lo) & (mmi < hi)
        if m.sum():
            curve.append((lo, hi, int(m.sum()), float(p_poly.numpy()[m].mean())))

    extra = [
        f"features                          {', '.join(CONTAMX_FEATURES)}",
        f"bank                              {s.n_bank} base sims "
        f"(contamination post hoc -- NO new simulations)",
        f"best val NLL                      {hist['best_val']:.4f}",
        f"training minutes                  {mins:.1f}",
        f"held-out predictive poly-CRPS     {ho:.4f}",
        f"SBC coverage 50/90/95             {c50:.3f} {c90:.3f} {c95:.3f}",
        "",
        "THE TEST -- a_max_mmi (a1):",
        f"  posterior mean {a1['mean']:+.3f} (sd {a1['sd']:.3f}), "
        f"90% CI [{a1['q05']:+.3f}, {a1['q95']:+.3f}]",
        f"  P(a1 < 0) = {a1['p_neg']:.3f}",
        "",
        "implied contamination probability by polygon max MMI "
        "(posterior mean parameters):",
    ]
    for lo, hi, n, p in curve:
        extra.append(f"  MMI [{lo},{hi}): n={n:5d}  pi_c = {p:.4f}")
    if recov:
        extra += ["", "recovery on simulated data (before the real fit):"]
        for k, v in recov.items():
            extra.append(f"  {k:24s} {v}")

    m = finalize(args.name, post, s, phase="6",
                 header=("Covariate-dependent contamination: "
                         "logit(pi_c,j) = a0 + a1*max_mmi + a2*log_pop.\n"
                         "Applied post hoc to the base bank, so it costs no "
                         "new simulations."),
                 extra_lines=extra, n_pred=args.n_pred)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, j, nm in zip(axes, [i_a0, i_a[0], i_lam],
                         ["a0 (intercept)", f"a_{CONTAMX_FEATURES[0]}",
                          "lambda_c"]):
        ax.hist(post[:, j].numpy(), bins=50, density=True, alpha=0.85)
        ax.axvline(0, ls="--", color="k", lw=1)
        ax.set_title(nm, fontsize=10)
    axes[1].set_xlabel(f"P(a1 < 0) = {a1['p_neg']:.3f}")
    fig.suptitle("npe_contamx: contamination-model posteriors (real data)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase6_{args.name}_coefs.png", dpi=140)
    plt.close(fig)

    rows = pd.DataFrame([{"param": nm, **fit_summary(post, j)}
                         for nm, j in [("a0", i_a0)]
                         + [(f"a_{f}", i_a[k])
                            for k, f in enumerate(CONTAMX_FEATURES)]
                         + [("lambda_c", i_lam)]])
    rows.to_csv(OUTPUT_DIR / f"phase6_{args.name}_coefs.csv", index=False)
    (OUTPUT_DIR / f"phase6_{args.name}_meta.json").write_text(json.dumps({
        "n_sims": s.n_bank, "features": list(CONTAMX_FEATURES),
        "a1": a1, "recovery": recov, "heldout_crps": ho,
        "sbc": [c50, c90, c95], "pi_c_by_mmi": curve,
        **{k: float(v) for k, v in m.items()}}, indent=2))
    print(f"wrote phase6_{args.name}_coefs.csv and the finalize artefacts")


if __name__ == "__main__":
    main()
