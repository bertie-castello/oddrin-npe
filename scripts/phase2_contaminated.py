"""Phase 2 (iii) -- NPE with the reporting-error (contamination) observation
model. The cheap test from the project brief: if underprediction of large
polygons disappears when the simulator can explain small spurious counts
through a contamination channel instead of inflating sigma, the
misspecification diagnosis is confirmed.

Training data trick: contamination acts on *reported counts* downstream of
the base simulator, so (pi_c, lambda_c) can be sampled and applied post-hoc
to the existing simulation bank -- no new simulations needed.

Usage: .venv/bin/python scripts/phase2_contaminated.py --max-sims 50000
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
import pandas as pd
import torch

from _common import metrics_block, pred_plot
from npe_oddrin import simbank
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR, PARAM_NAMES, UNIFORM_BOUNDS
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import (LAMBDA_C_MAX, PI_C_MAX, ContaminatedSimulator)
from npe_oddrin.simulator import MortalitySimulator

AUG_NAMES = PARAM_NAMES + ["pi_c", "lambda_c"]


def contaminate_bank(poly_log, total_log, poly_event_idx, seed=5):
    """Apply the reporting-error channel post-hoc to bank sims (log scale in/out).
    Returns (theta_extra (N,2), poly_log', total_log')."""
    torch.manual_seed(seed)
    N, P = poly_log.shape
    pi_c = torch.rand(N, 1) * PI_C_MAX
    lam = torch.rand(N, 1) * LAMBDA_C_MAX
    counts = (torch.exp(poly_log) - LOG_OFFSET).clamp_min(0.0)
    flag = torch.rand(N, P) < pi_c
    spurious = (1.0 + torch.poisson(lam.expand(N, P))) * flag
    counts = counts + spurious
    tot = (torch.exp(total_log) - LOG_OFFSET).clamp_min(0.0)
    add = torch.zeros_like(tot)
    add.index_add_(1, poly_event_idx, spurious)
    return (torch.cat([pi_c, lam], dim=1),
            torch.log(counts + LOG_OFFSET),
            torch.log(tot + add + LOG_OFFSET))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--name", default="npe_contam")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    args = ap.parse_args()

    events = load_events_cached()
    bank = simbank.load(args.max_sims)
    n_bank = bank["theta"].shape[0]
    print(f"bank: {n_bank} sims (contamination applied post-hoc)")

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    base_sim = MortalitySimulator(events)
    poly_is_train = train_ev_mask[base_sim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]
    poly_ev_train = base_sim.poly_event_index("Train")

    theta_extra, poly_x, event_x = contaminate_bank(poly_x, event_x, poly_ev_train)
    theta_aug = torch.cat([bank["theta"], theta_extra], dim=1)

    bounds = {**UNIFORM_BOUNDS, 12: (0.0, PI_C_MAX), 13: (0.0, LAMBDA_C_MAX)}
    model = NPEModel(events, subset="Train", use_poly=True, dim=14,
                     transform=ParamTransform(14, bounds))
    t0 = time.time()
    hist = train_npe(model, theta_aug, poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f}")
    save_model(model, args.name, meta={"n_sims": n_bank})

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_loss.png", dpi=130)
    plt.close(fig)

    # --- condition on real data ---
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    for k in range(14):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(AUG_NAMES[k], fontsize=9)
    axes.ravel()[14].axis("off"); axes.ravel()[15].axis("off")
    fig.suptitle(f"{args.name}: posterior marginals (real data), "
                 f"pi_c mean {post[:,12].mean():.3f}, lambda_c mean {post[:,13].mean():.1f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    # --- posterior predictive: reported (with contamination) and clean ---
    torch.manual_seed(11)
    n_pred = min(1000, args.post_samples)
    contam_sim = ContaminatedSimulator(events)
    pred_rep = contam_sim.simulate(post[:n_pred], subset="All")
    pred_cln = base_sim.simulate(post[:n_pred, :12], subset="All")

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    pred_plot(axes[0, 0], log_total.numpy(), pred_rep["total"].numpy(),
              train_ev.numpy(), "REPORTED predictive -- TOTAL")
    pred_plot(axes[0, 1], log_poly.numpy(), pred_rep["poly"].numpy(),
              train_poly.numpy(), "REPORTED predictive -- SUBNATIONAL")
    pred_plot(axes[1, 0], log_total.numpy(), pred_cln["total"].numpy(),
              train_ev.numpy(), "CLEAN predictive -- TOTAL")
    pred_plot(axes[1, 1], log_poly.numpy(), pred_cln["poly"].numpy(),
              train_poly.numpy(), "CLEAN predictive -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{args.name}_metrics.txt", "w") as fh:
        fh.write(f"bank {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\nposterior means:\n")
        for k, pn in enumerate(AUG_NAMES):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} (sd {post[:, k].std():.3f})\n")
        fh.write("\n== REPORTED predictive ==\n")
        metrics_block(log_total.numpy(), pred_rep["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred_rep["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred_rep["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred_rep["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)
        fh.write("\n== CLEAN predictive ==\n")
        metrics_block(log_poly.numpy(), pred_cln["poly"].numpy(),
                      train_poly.numpy(), "subnat / train (clean)", fh)
        metrics_block(log_poly.numpy(), pred_cln["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test (clean)", fh)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{args.name}_posterior.parquet")
    pd.DataFrame({"tensor": pred_rep["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{args.name}_predictive_poly.parquet")
    print("done:", args.name)


if __name__ == "__main__":
    main()
