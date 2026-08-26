"""Overlay the posterior marginals of two or more saved models, with priors.

The per-model figure `_phase5.finalize` writes is bare histograms with no
reference, which is fine as a run artefact and useless for a comparison. This
draws the same 12 mortality parameters for several models at once, against each
model's OWN prior and against ABC-SMC, so a shift is readable as a shift rather
than guessed at across two files.

Priors matter here because they are not shared: `npe_tauhi40` has tau ~ U(0, 4)
and `npe_subnat` has U(0, 2), and the point of the comparison is what moved when
that bound moved. Each model's uniform prior is drawn in its own colour, so a
posterior sitting flat on top of its prior is visible immediately -- the check
PHASE_LOG's Phase 7 notes insist on before claiming any parameter agrees with
anything.

Usage:
    python legacy/plot_posteriors.py npe_tauhi40 npe_subnat
    python legacy/plot_posteriors.py npe_tauhi40 npe_subnat --out tau_grid.png
    python legacy/plot_posteriors.py npe_twoscale npe_subnat --no-abc

Posteriors are found by globbing outputs/legacy/phase*_<name>_posterior.parquet.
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

from npe_oddrin.config import (LAPLACE_SCALE, LEGACY_OUTPUT_DIR, N_PARAMS, OUTPUT_DIR,
                               PARAM_NAMES, UNIFORM_BOUNDS)

COLOURS = ["tab:blue", "tab:orange", "tab:purple", "tab:brown"]

# Prior bounds that differ per model. Everything not listed uses UNIFORM_BOUNDS,
# so a new variant only needs an entry if it actually changed a prior.
MODEL_BOUNDS = {}


def model_bounds(name):
    """The model's own uniform bounds -- parsed from the name where a variant
    encodes them, so the prior drawn is the prior fitted."""
    from npe_oddrin.tauwide import parse_model_name, wide_bounds
    if name in MODEL_BOUNDS:
        return MODEL_BOUNDS[name]
    hit = parse_model_name(name)
    if hit is not None:
        return wide_bounds(hit[0], "base")     # only the tau column matters here
    return UNIFORM_BOUNDS


def load_draws(name):
    hits = sorted(LEGACY_OUTPUT_DIR.glob(f"phase*_{name}_posterior.parquet"))
    if not hits:
        raise SystemExit(f"no posterior parquet found for '{name}' -- looked for "
                         f"outputs/legacy/phase*_{name}_posterior.parquet")
    return np.stack(pd.read_parquet(hits[-1])["tensor"].to_numpy())


def load_abc():
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from legacy.phase3_eval import load_abcsmc_posterior
        theta, _ = load_abcsmc_posterior(4000)
        return np.asarray(theta)
    except Exception as e:
        print(f"(ABC-SMC overlay unavailable: {e})")
        return None


def kde(x, lo, hi, n=512):
    from scipy.stats import gaussian_kde
    g = np.linspace(lo, hi, n)
    return g, gaussian_kde(x)(g)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model names, first one highlighted")
    ap.add_argument("--out", default=None, help="filename under outputs/")
    ap.add_argument("--no-abc", action="store_true")
    ap.add_argument("--ncol", type=int, default=4)
    args = ap.parse_args()

    draws = {m: load_draws(m) for m in args.models}
    abc = None if args.no_abc else load_abc()

    nrow = int(np.ceil(N_PARAMS / args.ncol))
    fig, axes = plt.subplots(nrow, args.ncol,
                             figsize=(3.7 * args.ncol, 2.7 * nrow), squeeze=False)

    for k, ax in enumerate(axes.ravel()):
        if k >= N_PARAMS:
            ax.axis("off")
            continue
        # x-range: union of every posterior and every model's prior support
        los, his = [], []
        for m, A in draws.items():
            los.append(A[:, k].min()); his.append(A[:, k].max())
            b = model_bounds(m).get(k)
            if b:
                los.append(b[0]); his.append(b[1])
        if abc is not None and k < abc.shape[1]:
            los.append(np.quantile(abc[:, k], 0.001))
            his.append(np.quantile(abc[:, k], 0.999))
        lo, hi = min(los), max(his)
        pad = 0.03 * (hi - lo)
        lo, hi = lo - pad, hi + pad

        for j, (m, A) in enumerate(draws.items()):
            c = COLOURS[j % len(COLOURS)]
            ax.hist(A[:, k], bins=45, range=(lo, hi), density=True,
                    alpha=0.55 if j else 0.7, color=c, label=m)
            b = model_bounds(m).get(k)
            if b:      # this model's uniform prior, as a flat dashed segment
                ax.plot([b[0], b[1]], [1.0 / (b[1] - b[0])] * 2, ls="--", lw=1.2,
                        color=c, alpha=0.85)
                ax.axvline(b[1], ls=":", lw=1.0, color=c, alpha=0.7)

        if k not in UNIFORM_BOUNDS:     # Laplace(0, 0.2) prior on the betas
            g = np.linspace(lo, hi, 400)
            ax.plot(g, np.exp(-np.abs(g) / LAPLACE_SCALE) / (2 * LAPLACE_SCALE),
                    ls="--", lw=1.2, color="grey", alpha=0.9)

        if abc is not None and k < abc.shape[1]:
            g, d = kde(abc[:, k], lo, hi)
            ax.plot(g, d, lw=2, color="tab:green", alpha=0.9)

        ax.set_title(PARAM_NAMES[k], fontsize=10)
        ax.set_yticks([])
        ax.set_xlim(lo, hi)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="--", color="grey"))
    labels.append("prior (own bounds per colour)")
    if abc is not None:
        handles.append(plt.Line2D([], [], lw=2, color="tab:green"))
        labels.append("ABC-SMC")
    # Along the top, not in a corner: with 12 parameters on a 4x3 grid there is
    # no spare panel to hide a legend in.
    fig.legend(handles, labels, loc="upper center", fontsize=9,
               ncol=len(labels), bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("posterior marginals — " + " vs ".join(args.models), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = OUTPUT_DIR / (args.out or f"posteriors_{'_vs_'.join(args.models)}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

    # the numbers behind the picture
    print(f"\n{'param':22s} " + "  ".join(f"{m:>22s}" for m in args.models)
          + ("  " + f"{'ABC-SMC':>22s}" if abc is not None else ""))
    for k in range(N_PARAMS):
        row = f"{PARAM_NAMES[k]:22s} "
        for m in args.models:
            A = draws[m]
            row += f"  {A[:, k].mean():+8.3f} +- {A[:, k].std():<8.3f}"
        if abc is not None and k < abc.shape[1]:
            row += f"  {abc[:, k].mean():+8.3f} +- {abc[:, k].std():<8.3f}"
        print(row)


if __name__ == "__main__":
    main()
