"""Phase 9 -- per-polygon multiplicative reporting error (npe_polyerr).

Phase 8 showed tau is a sponge: at tau ~ U(0, 4) the posterior went to mode 4.0
and bought nothing (poly CRPS 0.0594 -> 0.0588, poly resid_big +1.62 -> +1.93),
while dragging mu into its own bound. This offers the variance somewhere else to
go — a per-polygon, two-sided, multiplicative term, nested at s_p = 0 — and asks
whether tau falls when it has a competitor.

See npe_oddrin/polyerr.py for the parameterisation and, importantly, for what
this channel structurally CANNOT do (0 * anything = 0, so it never creates
deaths where the simulator produced none).

**The test**: does tau fall from npe_subnat's 1.758 toward ABC-SMC's 0.921, and
does s_p come back clearly away from 0? Both must hold. s_p > 0 with tau
unmoved means the two are describing different things and the sponge is
untouched.

**Cost**: none. Applied post hoc to the existing base bank.

Validation before the real observation, in this order:
  1. `--selfcheck` — fit simulated observations with KNOWN s_p and report
     recovery. If s_p is not identifiable from 1078 polygons of which ~172 are
     nonzero, the real-data answer is noise and nothing below means anything.
  2. NEGATIVE CONTROL — fit an observation simulated at s_p = 0 exactly. If the
     posterior still puts s_p well away from 0, a large real-data s_p would be
     an artefact. Asserted, not eyeballed.
  3. Only then the real observation.

    python scripts/phase9_polyerr.py --selfcheck 30
    python scripts/phase9_polyerr.py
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
import torch

from _phase5 import Setup, finalize, heldout_crps, sbc_coverage
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.polyerr import BANK_SEED, S_P_MAX, polyerr_bank

I_TAU, I_SIGMA, I_S_P = 1, 0, 12

# Phase 2 / Phase 8 reference points (PHASE_LOG).
REF = {"npe_subnat": {"tau": 1.758, "sigma": 0.492, "poly_crps": 0.0594,
                      "poly_resid_big": 1.616},
       "npe_contam": {"tau": 1.508, "poly_crps": 0.0540,
                      "poly_resid_big": 1.56},
       "abcsmc": {"tau": 0.921, "sigma": 0.772}}


def col(post, k):
    c = post[:, k]
    return dict(mean=float(c.mean()), sd=float(c.std()),
                q05=float(c.quantile(0.05)), q50=float(c.quantile(0.5)),
                q95=float(c.quantile(0.95)))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="npe_polyerr")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bank-seed", type=int, default=BANK_SEED)
    ap.add_argument("--sbc-obs", type=int, default=40)
    ap.add_argument("--crps-obs", type=int, default=15)
    ap.add_argument("--selfcheck", type=int, default=30,
                    help="simulated observations for the recovery check "
                         "(0 disables)")
    ap.add_argument("--corrupt-total", action="store_true",
                    help="also corrupt the event total with its own draw; off "
                         "by default so the test isolates BETWEEN-POLYGON "
                         "dispersion (see polyerr.py)")
    ap.add_argument("--skip-sbc", action="store_true")
    args = ap.parse_args()

    s = Setup(variant="polyerr", max_sims=args.max_sims)
    s.sim.corrupt_total = args.corrupt_total
    print(f"bank: {s.n_bank} base sims, polygon reporting error applied post "
          f"hoc ({s.dim} parameters, corrupt_total={args.corrupt_total})",
          flush=True)

    theta_extra, poly_x, event_x = polyerr_bank(
        s.poly_tr, s.total_tr, seed=args.bank_seed,
        corrupt_total=args.corrupt_total)
    theta_aug = torch.cat([s.theta, theta_extra], dim=1)
    # Sanity: the channel must actually have changed the polygon columns, and
    # must NOT have touched the totals unless asked to.
    d_poly = float((poly_x - s.poly_tr).abs().mean())
    d_tot = float((event_x - s.total_tr).abs().mean())
    print(f"augmented bank: theta {tuple(theta_aug.shape)}; mean |d log poly| "
          f"{d_poly:.4f}, mean |d log total| {d_tot:.4f}", flush=True)
    assert d_poly > 1e-4, "the channel did nothing to the polygon columns"
    if not args.corrupt_total:
        assert d_tot == 0.0, "totals were modified with corrupt_total=False"

    torch.manual_seed(args.seed)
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
                                       "corrupt_total": args.corrupt_total,
                                       "best_val": hist["best_val"],
                                       "train_minutes": mins})

    def sample_fn(p, t, n):
        return model.sample(n, p, t)

    # --- 1. recovery on SIMULATED observations, before the real one ----------
    recov = {}
    if args.selfcheck:
        torch.manual_seed(91)
        th = s.prior.sample(args.selfcheck)[:, :s.dim]
        poly_o, tot_o = s.simulate_train_cols(th, seed=10_000_110)
        means, cover = [], []
        for k in range(args.selfcheck):
            post_k = model.sample(500, poly_o[k:k + 1], tot_o[k:k + 1])
            means.append(post_k.mean(0))
            lo, hi = post_k.quantile(0.05, dim=0), post_k.quantile(0.95, dim=0)
            cover.append(((th[k] >= lo) & (th[k] <= hi)).float())
        means = torch.stack(means)
        cover = torch.stack(cover).mean(0)
        from scipy.stats import spearmanr
        for nm, j in (("sigma", I_SIGMA), ("tau", I_TAU), ("s_p", I_S_P)):
            rho = float(spearmanr(th[:, j].numpy(), means[:, j].numpy()).statistic)
            # slope of E[.|x] on the truth: 1 = full recovery, 0 = none. The
            # Phase 7 lesson -- a rank correlation alone hid that w was flat.
            sl = float(np.polyfit(th[:, j].numpy(), means[:, j].numpy(), 1)[0])
            recov[nm] = {"spearman": rho, "slope": sl, "cov90": float(cover[j])}
            print(f"  recovery {nm:8s} spearman {rho:+.3f}  slope {sl:+.3f}  "
                  f"90% coverage {float(cover[j]):.2f}", flush=True)
        if recov["s_p"]["slope"] < 0.3:
            print("  WARNING: s_p is weakly identified; a real-data value is "
                  "largely prior and the comparison below is not evidence.",
                  flush=True)

        # --- 2. negative control: data generated at s_p = 0 exactly ----------
        torch.manual_seed(92)
        th0 = s.prior.sample(12)[:, :s.dim]
        th0[:, I_S_P] = 0.0
        poly0, tot0 = s.simulate_train_cols(th0, seed=10_000_111)
        sp0 = [float(model.sample(500, poly0[k:k + 1], tot0[k:k + 1])
                     [:, I_S_P].mean()) for k in range(th0.shape[0])]
        recov["negctrl_mean_s_p"] = float(np.mean(sp0))
        print(f"  negative control (truth s_p = 0): mean posterior s_p = "
              f"{np.mean(sp0):.3f}  [prior mean {S_P_MAX/2:.3f}]", flush=True)
        assert np.mean(sp0) < 0.6 * (S_P_MAX / 2), (
            "s_p does not come back near 0 when the truth IS 0, so a large "
            "real-data s_p would not be evidence of anything")

    c50 = c90 = c95 = float("nan")
    if not args.skip_sbc:
        c50, c90, c95 = sbc_coverage(sample_fn, s, n_obs=args.sbc_obs, n_draw=300)
    ho = heldout_crps(sample_fn, s, n_obs=args.crps_obs, n_draw=200)

    # --- 3. the real observation ---------------------------------------------
    post = model.sample(args.post_samples, s.poly_x_o, s.event_x_o)
    sp, tau, sig = col(post, I_S_P), col(post, I_TAU), col(post, I_SIGMA)
    p_sp_small = float((post[:, I_S_P] < 0.05).float().mean())
    sd_total = float((post[:, I_SIGMA]
                      * torch.sqrt(1 + post[:, I_TAU] ** 2)).mean())

    print(f"\nREAL DATA")
    print(f"  s_p   {sp['mean']:.3f} +- {sp['sd']:.3f}  "
          f"90% CI [{sp['q05']:.3f}, {sp['q95']:.3f}]   P(s_p < 0.05) = "
          f"{p_sp_small:.3f}")
    print(f"  tau   {tau['mean']:.3f} +- {tau['sd']:.3f}   "
          f"(npe_subnat {REF['npe_subnat']['tau']}, npe_contam "
          f"{REF['npe_contam']['tau']}, ABC-SMC {REF['abcsmc']['tau']})")
    print(f"  sigma {sig['mean']:.3f} +- {sig['sd']:.3f}   sd_total {sd_total:.3f}")
    moved = tau["mean"] < REF["npe_subnat"]["tau"] - 0.15
    real_sp = sp["mean"] > 0.1 and p_sp_small < 0.1
    if moved and real_sp:
        print("  => the competitor WORKED: s_p is clearly nonzero and tau fell. "
              "Between-polygon dispersion was part of what tau was absorbing.")
    elif real_sp:
        print("  => s_p is nonzero but tau did NOT fall. The two describe "
              "different things: multiplicative rescaling of existing counts is "
              "not the sponge's food. Points at the latent scale / at counts "
              "appearing where the model gives zero (npe_contam's channel).")
    else:
        print("  => s_p ~ 0. The data reject per-polygon multiplicative "
              "reporting error outright; tau is not absorbing this.")
    print(flush=True)

    extra = [
        f"per-polygon mean-one lognormal reporting error, s_p ~ U(0, {S_P_MAX})",
        f"corrupt_total                     {args.corrupt_total}",
        f"bank                              {s.n_bank} base sims "
        f"(applied post hoc -- NO new simulations)",
        f"best val NLL                      {hist['best_val']:.4f}",
        f"held-out predictive poly-CRPS     {ho:.4f}",
        f"SBC coverage 50/90/95             {c50:.3f} {c90:.3f} {c95:.3f}",
        "",
        "THE TEST:",
        f"  s_p   {sp['mean']:.3f} (sd {sp['sd']:.3f}), 90% CI "
        f"[{sp['q05']:.3f}, {sp['q95']:.3f}], P(s_p < 0.05) = {p_sp_small:.3f}",
        f"  tau   {tau['mean']:.3f} (sd {tau['sd']:.3f})   vs npe_subnat "
        f"{REF['npe_subnat']['tau']}, npe_contam {REF['npe_contam']['tau']}, "
        f"ABC-SMC {REF['abcsmc']['tau']}",
        f"  sigma {sig['mean']:.3f}, sd_total {sd_total:.3f}",
    ]
    if recov:
        extra += ["", "recovery on simulated data (before the real fit):"]
        for k, v in recov.items():
            extra.append(f"  {k:24s} {v}")

    m = finalize(args.name, post, s, phase="9",
                 header=("Per-polygon multiplicative reporting error. Nested: "
                         "s_p = 0 is npe_subnat.\nApplied post hoc to the base "
                         "bank, so it costs no new simulations."),
                 extra_lines=extra, n_pred=args.n_pred)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(post[:, I_S_P].numpy(), bins=50, density=True, alpha=0.85)
    axes[0].axvline(0, ls="--", color="k", lw=1)
    axes[0].plot([0, S_P_MAX], [1 / S_P_MAX] * 2, ls="--", color="grey")
    axes[0].set_title(f"s_p   (P(s_p<0.05) = {p_sp_small:.3f}; grey = prior)",
                      fontsize=10)
    axes[1].hist(post[:, I_TAU].numpy(), bins=50, density=True, alpha=0.85)
    for v, c, lab in ((REF["npe_subnat"]["tau"], "tab:orange", "npe_subnat"),
                      (REF["npe_contam"]["tau"], "tab:purple", "npe_contam"),
                      (REF["abcsmc"]["tau"], "tab:green", "ABC-SMC")):
        axes[1].axvline(v, ls="--", color=c, label=lab)
    axes[1].legend(fontsize=8)
    axes[1].set_title("tau -- did the competitor take its job?", fontsize=10)
    axes[2].plot(post[:, I_S_P].numpy(), post[:, I_TAU].numpy(), ".", ms=2,
                 alpha=0.3)
    axes[2].set_xlabel("s_p"); axes[2].set_ylabel("tau")
    axes[2].set_title("do they trade off? (negative slope = same job)",
                      fontsize=10)
    fig.suptitle("npe_polyerr: per-polygon reporting error vs the local field")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase9_{args.name}_coefs.png", dpi=140)
    plt.close(fig)

    corr = float(np.corrcoef(post[:, I_S_P].numpy(), post[:, I_TAU].numpy())[0, 1])
    (OUTPUT_DIR / f"phase9_{args.name}_meta.json").write_text(json.dumps({
        "n_sims": s.n_bank, "corrupt_total": args.corrupt_total,
        "s_p": sp, "tau": tau, "sigma": sig, "p_s_p_below_0p05": p_sp_small,
        "sd_total": sd_total, "corr_s_p_tau": corr, "recovery": recov,
        "heldout_crps": ho, "sbc": [c50, c90, c95],
        "best_val": hist["best_val"], "train_minutes": mins,
        "test_metrics": m}, indent=2))
    print(f"corr(s_p, tau) = {corr:+.3f}")
    print(f"wrote outputs/phase9_{args.name}_*")


if __name__ == "__main__":
    main()
