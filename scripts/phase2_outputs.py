"""Generate posterior/predictive outputs for an already-trained NPE model
(resume path if training post-processing was interrupted).

Usage: .venv/bin/python scripts/phase2_outputs.py --name npe_subnat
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

from _common import metrics_block, pred_plot
from npe_oddrin.config import OUTPUT_DIR, PARAM_NAMES, THETA_REF
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.npe import load_model
from npe_oddrin.simulator import MortalitySimulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_subnat")
    ap.add_argument("--post-samples", type=int, default=2000)
    args = ap.parse_args()
    name = args.name

    events = load_events_cached()
    model = load_model(events, name)
    sim = MortalitySimulator(events)
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)

    x_o_poly = log_poly[train_poly][None, :] if model.use_poly else None
    x_o_event = log_total[train_ev][None, :]

    torch.manual_seed(123)
    simc = sim.simulate(THETA_REF, subset="Train")
    post_ctrl = model.sample(args.post_samples,
                             simc["poly"] if model.use_poly else None,
                             simc["total"])
    post_real = model.sample(args.post_samples, x_o_poly, x_o_event)

    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for k, ax in enumerate(axes.ravel()):
        ax.hist(post_ctrl[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="simulated x_o (control)")
        ax.hist(post_real[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="real x_o")
        ax.axvline(THETA_REF[k].item(), color="k", ls="--", lw=1)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"{name}: posterior marginals (dashed = theta_ref, true for control)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_posteriors.png", dpi=140)
    plt.close(fig)

    torch.manual_seed(11)
    n_pred = min(1000, args.post_samples)
    pred = sim.simulate(post_real[:n_pred], subset="All")
    pred_tot, pred_pol = pred["total"].numpy(), pred["poly"].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pred_tot, train_ev.numpy(),
              f"{name} -- TOTAL mortality")
    pred_plot(axes[1], log_poly.numpy(), pred_pol, train_poly.numpy(),
              f"{name} -- SUBNATIONAL mortality")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{name}_metrics.txt", "w") as fh:
        fh.write("posterior means (real x_o) vs control vs theta_ref:\n")
        for k, pn in enumerate(PARAM_NAMES):
            fh.write(f"  {pn:22s} real {post_real[:, k].mean():+.3f} "
                     f"(sd {post_real[:, k].std():.3f})   "
                     f"ctrl {post_ctrl[:, k].mean():+.3f} "
                     f"(sd {post_ctrl[:, k].std():.3f})   "
                     f"ref {THETA_REF[k]:+.3f}\n")
        fh.write("\n")
        metrics_block(log_total.numpy(), pred_tot, train_ev.numpy(),
                      "total / train events", fh)
        metrics_block(log_total.numpy(), pred_tot, ~train_ev.numpy(),
                      "total / test events", fh)
        metrics_block(log_poly.numpy(), pred_pol, train_poly.numpy(),
                      "subnat / train polygons", fh)
        metrics_block(log_poly.numpy(), pred_pol, ~train_poly.numpy(),
                      "subnat / test polygons", fh)

    pd.DataFrame({"tensor": post_real.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pred_pol.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_poly.parquet")
    pd.DataFrame({"tensor": pred_tot.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_total.parquet")
    print("outputs regenerated for", name)


if __name__ == "__main__":
    main()
