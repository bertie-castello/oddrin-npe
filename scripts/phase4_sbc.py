"""Phase 4 -- simulation-based calibration of the multivariate NPE.

The question this exists to answer: **is rho = 0.9 the data's fault or the
flow's?** The control in phase4_train.py checks one theta; SBC sweeps the whole
prior, so it separates "the flow cannot learn rho" from "the flow learns rho
fine and the real data is misspecified". Same for the parameters currently
pinned at their bounds (tau ~ 1.9, mu_bd, sigma_bd) -- boundary-railing can be
a real signal or a flow that cannot put mass near the edge of its
logit-transformed support, and the rank histograms tell those apart.

Procedure: draw theta*_m ~ prior, simulate x_m from it, sample S draws from
q(theta | x_m), record the rank of theta*_m among them. Calibrated inference
=> ranks ~ Uniform. Shape of the deviation names the fault:
    flat        calibrated
    U-shaped    posteriors too NARROW (over-confident)
    n-shaped    posteriors too WIDE
    sloped      systematic BIAS in that parameter

CPU-only and amortised -- no refitting per dataset, so M datasets cost one
batched simulate() call plus M x S flow samples.

    python scripts/phase4_sbc.py --name npe_multi_245k --n-sbc 200

(A checkpoint saved before the per-impact-pooling change will not load: the
embedding's buffers changed. Retrain or use a post-change model.)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binom, chisquare, kstest

from npe_oddrin.config import (MULTI_PARAM_NAMES, MULTI_T_PARAM_NAMES,
                               N_PARAMS_MULTI_T, OUTPUT_DIR)
from npe_oddrin.data import load_events_cached, load_multi_impacts_cached
from npe_oddrin.multisim import MultiImpactSimulator, MultiStudentTSimulator
from npe_oddrin.npe import load_model
from npe_oddrin.priors import MultiPrior, MultiTPrior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_multi_245k")
    ap.add_argument("--n-sbc", type=int, default=200)
    ap.add_argument("--n-post", type=int, default=250)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    model = load_model(events, args.name)
    dim = model.hparams["dim"]
    is_t = dim == N_PARAMS_MULTI_T
    names = MULTI_T_PARAM_NAMES if is_t else MULTI_PARAM_NAMES
    prior = MultiTPrior() if is_t else MultiPrior()
    sim = (MultiStudentTSimulator if is_t else MultiImpactSimulator)(events, multi)
    print(f"{args.name}: {dim} params ({'Student-t' if is_t else 'Gaussian'} joint)")

    torch.manual_seed(args.seed)
    theta_true = prior.sample(args.n_sbc)
    # one batched call = M independent datasets, each from its own theta*
    out = sim.simulate(theta_true, subset="Train",
                       seed=args.seed + 10_000_019)
    poly_x, event_x = out["poly"], out["total"]

    M, S = args.n_sbc, args.n_post
    ranks = np.zeros((M, dim), dtype=int)
    post_sd = np.zeros((M, dim))
    post_mean = np.zeros((M, dim))
    covered = {a: np.zeros((M, dim), bool) for a in (0.5, 0.8, 0.9, 0.95)}
    for m in range(M):
        s = model.sample(S, poly_x[m: m + 1], event_x[m: m + 1])
        ranks[m] = (s < theta_true[m][None, :]).sum(0).numpy()
        post_sd[m] = s.std(0).numpy()
        post_mean[m] = s.mean(0).numpy()
        for a in covered:
            lo = torch.quantile(s, (1 - a) / 2, dim=0)
            hi = torch.quantile(s, 1 - (1 - a) / 2, dim=0)
            covered[a][m] = ((theta_true[m] >= lo) & (theta_true[m] <= hi)).numpy()
        if (m + 1) % 50 == 0:
            print(f"  {m+1}/{M}", flush=True)

    prior_sd = prior.sample(20000).std(0).numpy()
    contraction = post_sd.mean(0) / prior_sd
    rmse = np.sqrt(((post_mean - theta_true.numpy()) ** 2).mean(0))

    n_bins = 10
    lo_b, hi_b = binom.ppf(0.005, M, 1 / n_bins), binom.ppf(0.995, M, 1 / n_bins)
    fig, axes = plt.subplots(4, 5, figsize=(17, 10))
    for k, ax in enumerate(axes.ravel()):
        if k >= dim:
            ax.axis("off"); continue
        ax.hist(ranks[:, k], bins=np.linspace(0, S, n_bins + 1),
                color="tab:blue", alpha=0.8)
        ax.axhspan(lo_b, hi_b, color="grey", alpha=0.25)
        ax.set_title(f"{names[k]}  (c={contraction[k]:.2f})", fontsize=9)
    fig.suptitle(f"SBC rank histograms, {args.name} (M={M}, S={S}); "
                 "grey = 99% binomial band; c = posterior/prior sd")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_sbc_{args.name}.png", dpi=140)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase4_sbc_{args.name}.txt", "w") as fh:
        def w(s=""):
            print(s); fh.write(s + "\n")
        w(f"SBC for {args.name}: M={M}, S={S}, {dim} params")
        w("")
        w("credible-interval empirical coverage (target = nominal):")
        for a in sorted(covered):
            cv = covered[a].mean(0)
            w(f"  {int(a*100)}%: mean {cv.mean():.3f}")
        w("")
        w(f"{'param':22s} {'contract':>9s} {'rmse':>8s} {'chi2 p':>8s} "
          f"{'KS p':>8s} {'cov90':>7s}  flag")
        cv90 = covered[0.9].mean(0)
        for k, pn in enumerate(names):
            cnt, _ = np.histogram(ranks[:, k], bins=np.linspace(0, S, n_bins + 1))
            p_chi = chisquare(cnt).pvalue
            # KS against uniform on the normalised ranks
            p_ks = kstest((ranks[:, k] + np.random.uniform(size=M)) / (S + 1),
                          "uniform").pvalue
            flag = ""
            if p_chi < 0.01 or p_ks < 0.01:
                flag = "MISCALIBRATED"
            elif p_chi < 0.05 or p_ks < 0.05:
                flag = "borderline"
            w(f"  {pn:20s} {contraction[k]:9.3f} {rmse[k]:8.3f} {p_chi:8.3f} "
              f"{p_ks:8.3f} {cv90[k]:7.2f}  {flag}")
        w("")
        w("Reading it: flat ranks (high p) = calibrated. A U-shape with cov90 "
          "well BELOW 0.90 means over-confident posteriors; an n-shape with "
          "cov90 above 0.90 means over-wide ones; a slope means bias.")
    print(f"\nwrote outputs/phase4_sbc_{args.name}.png/.txt")


if __name__ == "__main__":
    main()
