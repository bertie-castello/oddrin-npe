"""Phase 1b -- simulation-based calibration of the trained custom NPE.

For M fresh prior draws theta*_m with simulated observations x_m, sample S
posterior draws from q(theta | x_m) and compute the rank of theta*_m per
dimension. Well-calibrated => ranks ~ Uniform{0..S}. Also reports central
credible-interval empirical coverage (the TARP-style curve for marginals)
and posterior contraction (posterior sd / prior sd).

Run AFTER phase2_train.py:
    .venv/bin/python scripts/phase1_sbc.py --name npe_subnat --n-sbc 200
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

from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.npe import load_model
from _phase5 import VARIANTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_subnat")
    ap.add_argument("--n-sbc", type=int, default=200)
    ap.add_argument("--n-post", type=int, default=250)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="base")
    ap.add_argument("--rho", type=float, default=None,
                    help="optional fixed GRF range used by the trained model")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    events = load_events_cached()
    model = load_model(events, args.name)
    sim_cls, prior_cls, _, dim, _, param_names = VARIANTS[args.variant]
    sim_kw = {"device": args.device}
    if args.rho is not None:
        sim_kw["rho"] = args.rho
    sim = sim_cls(events, **sim_kw)
    prior = prior_cls()

    torch.manual_seed(args.seed)
    theta_true = prior.sample(args.n_sbc)[:, :dim]
    # Independent RNG stream for simulator noise. Reusing args.seed resets the
    # stream after theta was drawn and couples Uniform prior coordinates to
    # Normal/GRF errors, invalidating SBC.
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
            print(f"{m+1}/{M}", flush=True)

    prior_sd = prior.sample(20000)[:, :dim].std(0).numpy()
    contraction = post_sd.mean(0) / prior_sd
    rmse = np.sqrt(((post_mean - theta_true.numpy()) ** 2).mean(0))

    # rank histograms
    ncol = 4
    nrow = int(np.ceil(dim / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.7 * nrow), squeeze=False)
    n_bins = 10
    from scipy.stats import binom
    lo_b = binom.ppf(0.005, M, 1 / n_bins)
    hi_b = binom.ppf(0.995, M, 1 / n_bins)
    for k, ax in enumerate(axes.ravel()[:dim]):
        ax.hist(ranks[:, k], bins=np.linspace(0, S, n_bins + 1),
                color="tab:blue", alpha=0.8)
        ax.axhspan(lo_b, hi_b, color="grey", alpha=0.25)
        ax.set_title(f"{param_names[k]}  (c={contraction[k]:.2f})", fontsize=9)
    for ax in axes.ravel()[dim:]:
        ax.axis("off")
    fig.suptitle(f"SBC rank histograms, {args.name} (M={M}, S={S}); "
                 "grey = 99% binomial band; c = posterior/prior sd")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase1_sbc_{args.name}.png", dpi=140)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase1_sbc_{args.name}.txt", "w") as fh:
        def w(s=""):
            print(s); fh.write(s + "\n")
        w(f"SBC for {args.name}: M={M}, S={S}, variant={args.variant}, "
          f"rho={args.rho}, simulator_device={args.device}")
        w("credible-interval empirical coverage (target = nominal):")
        for a in sorted(covered):
            cv = covered[a].mean(0)
            w(f"  {int(a*100)}%: mean {cv.mean():.3f}  per-dim "
              + " ".join(f"{c:.2f}" for c in cv))
        w("")
        w("posterior contraction (post sd / prior sd) and RMSE of post mean:")
        for k, pn in enumerate(param_names):
            w(f"  {pn:22s} contraction {contraction[k]:.3f}   rmse {rmse[k]:.3f}")
        # chi^2 uniformity p-values on ranks
        from scipy.stats import chisquare
        w("")
        w("rank-uniformity chi^2 p-values (10 bins):")
        for k, pn in enumerate(param_names):
            cnt, _ = np.histogram(ranks[:, k], bins=np.linspace(0, S, n_bins + 1))
            p = chisquare(cnt).pvalue
            w(f"  {pn:22s} p = {p:.3f}")


if __name__ == "__main__":
    main()
