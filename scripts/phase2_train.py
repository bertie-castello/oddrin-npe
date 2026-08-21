"""Phase 2 -- train the custom NPE (embedding + NSF) on the simulation bank.

Usage:
    .venv/bin/python scripts/phase2_train.py --target subnat --max-sims 50000
    .venv/bin/python scripts/phase2_train.py --target total

Steps:
  1. load bank, restrict x to Train-event columns;
  2. train single-round NPE (theta ~ prior);
  3. sanity control: condition on a SIMULATED observation at theta_ref ->
     posterior should concentrate near theta_ref (well-specified control);
  4. condition on the REAL observations -> posterior + posterior predictive
     over all 170 events; plots + metrics like the Phase 0 baselines.

Artifacts: cache/npe_<name>.pt, outputs/phase2_<name>_*.png / .txt / parquet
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

# NOTE: metrics_block/pred_plot are imported from _common, NOT redefined here.
# This script used to carry its own copies predating the randomised-tie PIT fix
# in _common.py; the local coverage used a plain q = P(sim < y), which counts
# every zero-count polygon as falling below the 5% quantile and drove reported
# coverage to ~0.09 instead of ~0.93. Every other phase script already imports
# the shared versions -- keep it that way so metrics stay comparable.
from _common import metrics_block, pred_plot
from npe_oddrin import simbank
from npe_oddrin.config import (LOG_OFFSET, OUTPUT_DIR, PARAM_NAMES, THETA_REF)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.simulator import MortalitySimulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["subnat", "total"], default="subnat")
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0,
                    help="training seed: controls weight init, the train/val "
                         "split and minibatch order. Evaluation seeds are held "
                         "fixed, so differences across --seed are pure "
                         "training variability (the replicate noise floor).")
    args = ap.parse_args()
    name = args.name or f"npe_{args.target}"

    events = load_events_cached()
    bank = simbank.load(args.max_sims)
    n_bank = bank["theta"].shape[0]
    print(f"bank: {n_bank} sims; target={args.target}")

    # Train-event columns only for conditioning
    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    sim_ = MortalitySimulator(events)
    poly_train_cols = sim_.poly_event_index("All")
    poly_is_train = train_ev_mask[poly_train_cols]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]

    use_poly = args.target == "subnat"
    torch.manual_seed(args.seed)
    model = NPEModel(events, subset="Train", use_poly=use_poly)
    t0 = time.time()
    hist = train_npe(model, bank["theta"], poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience,
                     seed=args.seed)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f} "
          f"(n_sims={n_bank}, seed={args.seed}, epochs_run={len(hist['train'])})")
    save_model(model, name, meta={"n_sims": n_bank, "target": args.target,
                                  "seed": args.seed,
                                  "epochs_run": len(hist["train"]),
                                  "best_val": hist["best_val"],
                                  "train_minutes": train_time / 60})

    # --- loss curve ---
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_loss.png", dpi=130)
    plt.close(fig)

    # --- observations ---
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    x_o_poly = log_poly[train_poly][None, :]
    x_o_event = log_total[train_ev][None, :]

    # --- control: simulated observation at theta_ref ---
    torch.manual_seed(123)
    simc = sim_.simulate(THETA_REF, subset="Train")
    ctrl_poly, ctrl_event = simc["poly"], simc["total"]
    post_ctrl = model.sample(args.post_samples, ctrl_poly, ctrl_event)

    # --- real observation ---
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

    # --- posterior predictive on all 170 events ---
    torch.manual_seed(11)
    n_pred = min(1000, args.post_samples)
    pred = sim_.simulate(post_real[:n_pred], subset="All")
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
        fh.write(f"bank sims {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\n")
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

    # save posterior + predictive samples (parquet, like existing scripts)
    pd.DataFrame({"tensor": post_real.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pred_pol.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_poly.parquet")
    pd.DataFrame({"tensor": pred_tot.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_total.parquet")
    print("saved model + outputs under name", name)


if __name__ == "__main__":
    main()
