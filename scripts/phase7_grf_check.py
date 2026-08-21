"""Phase 7 -- validate the two-scale GRF before spending GPU hours on it.

Three checks, all cheap, all on a real event's exposed cells:

  1. marginal variance is 1 for every w  (the mixture must be a pure SHAPE
     change -- if it is not, w and tau are confounded and the whole experiment
     is uninterpretable);
  2. empirical covariance matches w exp(-h/rho_s) + (1-w) exp(-h/rho_l);
  3. the circulant embedding stays PSD at the short range, where the padding
     (5*rho) and the minimum torus (10*rho) are both much smaller than at
     rho = 1.

Plus the practical numbers: throughput against the single-scale sampler, and
the polygon-scale correlations that motivate rho_short in the first place.

Usage:
    .venv/bin/python -W ignore scripts/phase7_grf_check.py
    python scripts/phase7_grf_check.py --device cuda --draws 4000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from npe_oddrin.config import CELL_RES, OUTPUT_DIR, RHO_H, resolve_sim_device
from npe_oddrin.data import load_events_cached
from npe_oddrin.grf import TwoScaleGRF, make_grf_sampler
from npe_oddrin.twoscale import (RHO_SHORT, half_correlation_range,
                                 mixture_correlation)


def empirical_cov_by_distance(fields, r, c, n_bins=40, h_max=2.0,
                              max_pairs=400_000, seed=0):
    """Binned empirical covariance of `fields` (n, J) at cell coords (r, c)."""
    g = torch.Generator().manual_seed(seed)
    J = fields.shape[1]
    i = torch.randint(0, J, (max_pairs,), generator=g)
    j = torch.randint(0, J, (max_pairs,), generator=g)
    h = torch.sqrt((r[i] - r[j]) ** 2 + (c[i] - c[j]) ** 2)
    keep = h <= h_max
    i, j, h = i[keep], j[keep], h[keep]
    prod = (fields[:, i] * fields[:, j]).mean(dim=0)
    edges = torch.linspace(0.0, h_max, n_bins + 1)
    b = torch.bucketize(h, edges) - 1
    b = b.clamp(0, n_bins - 1)
    centres, cov, counts = [], [], []
    for k in range(n_bins):
        m = b == k
        if m.sum() < 50:
            continue
        centres.append(h[m].mean().item())
        cov.append(prod[m].mean().item())
        counts.append(int(m.sum()))
    return np.array(centres), np.array(cov), np.array(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--draws", type=int, default=3000)
    ap.add_argument("--rho-short", type=float, default=RHO_SHORT)
    ap.add_argument("--event", type=int, default=None,
                    help="event index; default = the largest by exposed cells")
    ap.add_argument("--weights", type=float, nargs="*",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0])
    args = ap.parse_args()

    dev = resolve_sim_device(args.device)
    events = load_events_cached()
    i = args.event
    if i is None:
        i = int(np.argmax([len(e.exposed_idx) for e in events]))
    e = events[i]
    J = len(e.exposed_idx)
    print(f"device={dev}  event {i} ({e.name})  grid {e.nrow}x{e.ncol}  "
          f"exposed {J} cells  draws={args.draws}", flush=True)
    print(f"rho_short={args.rho_short}  rho_long={RHO_H}\n", flush=True)

    torch.manual_seed(0)
    ts = TwoScaleGRF(e.nrow, e.ncol, e.exposed_idx, rho_short=args.rho_short,
                     rho_long=RHO_H, device=dev)
    # check 3: PSD -- make_grf_sampler raises if the embedding cannot be made
    # PSD, so reaching this line at all is the check passing.
    for tag, s in (("short", ts.short), ("long", ts.long)):
        kind = type(s).__name__
        extra = (f"embedding {s.grf.M}x{s.grf.N}" if hasattr(s, "grf")
                 else f"cholesky {s.J}x{s.J}")
        print(f"  {tag:5s} sampler: {kind:12s} {extra}")
    print()

    r = (e.exposed_idx // e.ncol).float() * CELL_RES
    c = (e.exposed_idx % e.ncol).float() * CELL_RES

    z_s, z_l = ts.draw_pair(args.draws)
    z_s, z_l = z_s.cpu(), z_l.cpu()

    # --- checks 1 and 2, per mixing weight ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rows = []
    h_plot = torch.linspace(0, 2.0, 400)
    for w in args.weights:
        z = float(np.sqrt(w)) * z_s + float(np.sqrt(1 - w)) * z_l
        var = z.var(dim=0).mean().item()
        var_of_var = z.var(dim=0).std().item()
        hh, cc, _ = empirical_cov_by_distance(z, r, c)
        target = mixture_correlation(torch.tensor(hh), w,
                                     args.rho_short, RHO_H).numpy()
        max_err = float(np.abs(cc - target).max())
        hr = float(half_correlation_range(w, args.rho_short, RHO_H))
        rows.append((w, var, var_of_var, max_err, hr))
        col = plt.get_cmap("viridis")(w * 0.85)
        axes[0].plot(hh, cc, "o", ms=3, color=col, alpha=0.8)
        axes[0].plot(h_plot, mixture_correlation(h_plot, w, args.rho_short,
                                                 RHO_H).numpy(),
                     "-", color=col, lw=1.4, label=f"w = {w:.2f}")
        axes[1].plot(hh, cc - target, "-", color=col, lw=1.2,
                     label=f"w = {w:.2f}")

    print(f"{'w':>6} {'mean var':>9} {'sd across cells':>16} "
          f"{'max |cov err|':>14} {'half-corr range':>16}")
    for w, var, vv, err, hr in rows:
        print(f"{w:6.2f} {var:9.4f} {vv:16.4f} {err:14.4f} {hr:16.3f}")
    print("\n(check 1 passes if mean var ~ 1.000 for EVERY w; check 2 if "
          "max |cov err| is within Monte-Carlo noise, ~2/sqrt(draws) = "
          f"{2 / np.sqrt(args.draws):.4f})")

    axes[0].set_xlabel("separation h (degrees)")
    axes[0].set_ylabel("correlation")
    axes[0].set_title("empirical (points) vs target (lines)")
    axes[0].legend(fontsize=8)
    for x, lab in ((0.241, "median polygon scale"), (0.691, "median bbox scale")):
        for ax in axes:
            ax.axvline(x, ls=":", color="grey", lw=1)
        axes[0].annotate(lab, (x, 0.92), fontsize=6.5, rotation=90,
                         va="top", ha="right", color="grey")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xlabel("separation h (degrees)")
    axes[1].set_ylabel("empirical - target")
    axes[1].set_title("residual")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Two-scale GRF validation -- {e.name}, {args.draws} draws, "
                 f"rho_short = {args.rho_short}, rho_long = {RHO_H}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase7_grf_check.png", dpi=150)
    plt.close(fig)

    # --- the motivating numbers ---
    print("\ncorrelation between two points at the polygon scale:")
    for h in (0.241, 0.5, 0.691, 1.0):
        c1 = float(mixture_correlation(h, 0.0, args.rho_short, RHO_H))
        c2 = float(mixture_correlation(h, 1.0, args.rho_short, RHO_H))
        print(f"  h = {h:.3f} deg   rho=1 only: {c1:.3f}    "
              f"rho={args.rho_short} only: {c2:.3f}")

    # --- throughput ---
    single = make_grf_sampler(e.nrow, e.ncol, e.exposed_idx, device=dev)
    n = 256
    for tag, fn in (("single-scale", lambda: single.draw(n)),
                    ("two-scale", lambda: ts.draw_pair(n))):
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"{tag:14s} {5 * n / (time.time() - t0):8.0f} fields/s")

    print("\nwrote outputs/phase7_grf_check.png")


if __name__ == "__main__":
    main()
