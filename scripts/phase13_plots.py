"""Phase 13c -- posterior diagnostics for npe_zipoly_lam642.

Two questions motivated these plots:

  * tau came off its bound (npe_subnat 1.786 against a U(0,2) prior, i.e.
    railing; zipoly_lam642 1.322). Is that a genuinely interior posterior or
    just a wider smear?
  * pi_zi contracted only 0.06 from its prior. Is it unidentified in the sense
    of "the data says nothing", or identified-but-traded-off against the
    fragility parameters?

Panel 1 overlays each marginal with its PRIOR and, for the 12 shared
parameters, with npe_subnat's posterior; contraction 1 - sd_post/sd_prior is
annotated so identification is read off the figure rather than asserted.

Panel 2 is a corner plot over (sigma, tau, mu, kappa, pi_zi) with Pearson r, to
show what pi_zi trades against. A parameter that is weakly identified MARGINALLY
but strongly correlated with mu/kappa is a different situation from one the data
is silent about -- the first says the channel and the fragility curve explain
the same variation, which is the phase 13 diagnosis.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from npe_oddrin.config import (LAPLACE_SCALE, OUTPUT_DIR, PARAM_NAMES,
                               UNIFORM_BOUNDS)

NAMES = PARAM_NAMES + ["pi_zi"]
PI_BOUNDS = (0.0, 1.0)


def prior_sd(i):
    if i in UNIFORM_BOUNDS:
        lo, hi = UNIFORM_BOUNDS[i]
        return (hi - lo) / np.sqrt(12)
    if i == 12:
        return (PI_BOUNDS[1] - PI_BOUNDS[0]) / np.sqrt(12)
    return LAPLACE_SCALE * np.sqrt(2.0)          # Laplace(0, b) sd = b*sqrt(2)


def prior_curve(i, xs):
    if i in UNIFORM_BOUNDS:
        lo, hi = UNIFORM_BOUNDS[i]
        return np.where((xs >= lo) & (xs <= hi), 1.0 / (hi - lo), 0.0)
    if i == 12:
        lo, hi = PI_BOUNDS
        return np.where((xs >= lo) & (xs <= hi), 1.0 / (hi - lo), 0.0)
    return np.exp(-np.abs(xs) / LAPLACE_SCALE) / (2 * LAPLACE_SCALE)


def load(name, k):
    a = np.array(pd.read_parquet(
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")["tensor"].tolist(),
        dtype=np.float32)
    return a[:, :k]


def main():
    zi = load("npe_zipoly_lam642", 13)
    sub = load("npe_subnat", 12)

    fig, axes = plt.subplots(4, 4, figsize=(16, 11))
    for k, ax in enumerate(axes.ravel()):
        if k >= len(NAMES):
            ax.axis("off")
            continue
        v = zi[:, k]
        lo = min(v.min(), sub[:, k].min() if k < 12 else v.min())
        hi = max(v.max(), sub[:, k].max() if k < 12 else v.max())
        pad = 0.15 * (hi - lo + 1e-9)
        xs = np.linspace(lo - pad, hi + pad, 400)
        ax.plot(xs, prior_curve(k, xs), color="0.45", ls="--", lw=1.4,
                label="prior")
        if k < 12:
            ax.hist(sub[:, k], bins=45, density=True, alpha=0.45,
                    color="tab:orange", label="npe_subnat")
        ax.hist(v, bins=45, density=True, alpha=0.6, color="tab:blue",
                label="npe_zipoly_lam642")
        if k in UNIFORM_BOUNDS or k == 12:
            b = UNIFORM_BOUNDS.get(k, PI_BOUNDS)
            for edge in b:
                ax.axvline(edge, color="crimson", lw=1.1, alpha=0.8)
        contr = 1 - v.std() / prior_sd(k)
        ax.set_title(f"{NAMES[k]}   contraction {contr:+.2f}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("npe_zipoly_lam642 posterior marginals — prior (dashed), "
                 "npe_subnat (orange), prior bounds in red\n"
                 "contraction = 1 - sd(posterior)/sd(prior); ~0 means the data "
                 "did not constrain the parameter", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    f1 = OUTPUT_DIR / "phase13_zipoly_lam642_posteriors.png"
    fig.savefig(f1, dpi=140)
    plt.close(fig)

    idx = [0, 1, 2, 3, 12]
    n = len(idx)
    fig, axes = plt.subplots(n, n, figsize=(12, 12))
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            ax = axes[a, b]
            ax.tick_params(labelsize=6)
            if a == b:
                ax.hist(zi[:, ia], bins=40, color="tab:blue", alpha=0.75)
                ax.set_yticks([])
            elif a > b:
                ax.scatter(zi[:, ib], zi[:, ia], s=3, alpha=0.15,
                           color="tab:blue", edgecolors="none")
                r = np.corrcoef(zi[:, ib], zi[:, ia])[0, 1]
                ax.set_title(f"r = {r:+.2f}", fontsize=8,
                             color="crimson" if abs(r) > 0.4 else "0.3")
            else:
                ax.axis("off")
            if a == n - 1:
                ax.set_xlabel(NAMES[ib], fontsize=9)
            if b == 0 and a > 0:
                ax.set_ylabel(NAMES[ia], fontsize=9)
    fig.suptitle("npe_zipoly_lam642 — joint posterior over the error/fragility "
                 "parameters and the zero channel", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    f2 = OUTPUT_DIR / "phase13_zipoly_lam642_corner.png"
    fig.savefig(f2, dpi=140)
    plt.close(fig)

    print("contraction (1 - sd_post/sd_prior):")
    for k in range(13):
        print(f"  {NAMES[k]:22s} {1 - zi[:, k].std() / prior_sd(k):+.3f}"
              + (f"   [npe_subnat {1 - sub[:, k].std() / prior_sd(k):+.3f}]"
                 if k < 12 else ""))
    print(f"\nwrote {f1}\n       {f2}")


if __name__ == "__main__":
    main()
