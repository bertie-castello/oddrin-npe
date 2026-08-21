"""Phase 2 (iii-c) -- NPE with skewed (fat-right-tail) Student-t event errors,
optionally combined with the contamination reporting channel.

  --variant plain : 14 params (12 base + nu + skew), trained on the skew-t
                    bank (cache/simbank_skt, built here if missing)
  --variant contam: 16 params (+ pi_c, lambda_c), contamination applied
                    post-hoc to the same bank -- no new simulations

Usage:
    .venv/bin/python scripts/phase2_skewt.py --variant plain
    .venv/bin/python scripts/phase2_skewt.py --variant contam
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
from npe_oddrin.config import (CACHE_DIR, OUTPUT_DIR, PARAM_NAMES,
                               UNIFORM_BOUNDS)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import (LAMBDA_C_MAX, NU_MAX, NU_MIN, PI_C_MAX,
                                   SKEW_MAX, SKEW_MIN, ContaminatedSimulator,
                                   SkewTPrior, SkewTSimulator)

BANK_SKT = CACHE_DIR / "simbank_skt"
SKT_NAMES = PARAM_NAMES + ["nu", "skew"]


def contaminate(poly_log, total_log, poly_event_idx, seed=5):
    from npe_oddrin.config import LOG_OFFSET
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
    ap.add_argument("--variant", choices=["plain", "contam"], default="plain")
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    args = ap.parse_args()
    name = "npe_skewt" if args.variant == "plain" else "npe_skewt_contam"

    events = load_events_cached()
    skt = SkewTSimulator(events)

    simbank.build(args.bank_target, events, sim=skt, prior=SkewTPrior(),
                  bank_dir=BANK_SKT, seed0=9000)
    bank = simbank.load(bank_dir=BANK_SKT)
    n_bank = bank["theta"].shape[0]
    print(f"skew-t bank: {n_bank} sims", flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev_mask[skt.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]
    theta = bank["theta"]

    bounds = {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (SKEW_MIN, SKEW_MAX)}
    names = list(SKT_NAMES)
    if args.variant == "contam":
        extra, poly_x, event_x = contaminate(
            poly_x, event_x, skt.poly_event_index("Train"))
        theta = torch.cat([theta, extra], dim=1)
        bounds.update({14: (0.0, PI_C_MAX), 15: (0.0, LAMBDA_C_MAX)})
        names += ["pi_c", "lambda_c"]
    dim = theta.shape[1]

    model = NPEModel(events, subset="Train", use_poly=True, dim=dim,
                     transform=ParamTransform(dim, bounds))
    t0 = time.time()
    hist = train_npe(model, theta, poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f}")
    save_model(model, name, meta={"n_sims": n_bank})

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_loss.png", dpi=130)
    plt.close(fig)

    # --- condition on real data ---
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    for k in range(dim):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(names[k], fontsize=9)
    for k in range(dim, 16):
        axes.ravel()[k].axis("off")
    fig.suptitle(f"{name}: posterior marginals (real data); "
                 f"nu {post[:,12].mean():.1f}, skew {post[:,13].mean():+.2f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_posteriors.png", dpi=140)
    plt.close(fig)

    # --- posterior predictive with the model's OWN error structure ---
    torch.manual_seed(11)
    n_pred = min(1000, args.post_samples)
    if args.variant == "contam":
        own_sim = ContaminatedSimulator(events, base=skt, n_base=14)
    else:
        own_sim = skt
    pred = own_sim.simulate(post[:n_pred], subset="All")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pred["total"].numpy(),
              train_ev.numpy(), f"{name} -- TOTAL")
    pred_plot(axes[1], log_poly.numpy(), pred["poly"].numpy(),
              train_poly.numpy(), f"{name} -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{name}_metrics.txt", "w") as fh:
        fh.write(f"bank {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\nposterior means:\n")
        for k, pn in enumerate(names):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} (sd {post[:, k].std():.3f})\n")
        fh.write("\n== own-model predictive ==\n")
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pred["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_predictive_poly.parquet")
    print("done:", name)


if __name__ == "__main__":
    main()
