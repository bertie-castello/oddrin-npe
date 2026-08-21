"""Phase 2 (iii-d) -- Student-t latent errors + multiplicative (lognormal)
per-event reporting error on counts. 15 params: 12 base + nu + m_r + s_r.

The reporting channel is observation-scale, so it applies POST-HOC to the
existing Student-t bank (cache/simbank_t) -- no new simulations.

Usage: .venv/bin/python scripts/phase2_mrep.py
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from _common import metrics_block, pred_plot
from npe_oddrin import simbank
from npe_oddrin.config import (CACHE_DIR, OUTPUT_DIR, PARAM_NAMES,
                               UNIFORM_BOUNDS)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import (M_R_MAX, M_R_MIN, NU_MAX, NU_MIN, S_R_MAX,
                                   S_R_MIN, ReportingErrorSimulator,
                                   StudentTSimulator, apply_reporting_error)

BANK_T = CACHE_DIR / "simbank_t"
NAMES = PARAM_NAMES + ["nu", "m_r", "s_r"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="npe_mrep")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    args = ap.parse_args()

    events = load_events_cached()
    tsim = StudentTSimulator(events)
    bank = simbank.load(bank_dir=BANK_T)
    n_bank = bank["theta"].shape[0]
    print(f"student-t bank: {n_bank} sims (reporting error applied post-hoc)",
          flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev_mask[tsim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]

    extra, poly_x, event_x = apply_reporting_error(
        poly_x, event_x, tsim.poly_event_index("Train"))
    theta = torch.cat([bank["theta"], extra], dim=1)     # (N, 15)

    bounds = {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX),
              13: (M_R_MIN, M_R_MAX), 14: (S_R_MIN, S_R_MAX)}
    model = NPEModel(events, subset="Train", use_poly=True, dim=15,
                     transform=ParamTransform(15, bounds))
    t0 = time.time()
    hist = train_npe(model, theta, poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f}")
    save_model(model, args.name, meta={"n_sims": n_bank})

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_loss.png", dpi=130)
    plt.close(fig)

    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    for k in range(15):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(NAMES[k], fontsize=9)
    axes.ravel()[15].axis("off")
    fig.suptitle(f"{args.name}: posterior (real data); nu {post[:,12].mean():.1f}, "
                 f"m_r {post[:,13].mean():+.3f}, s_r {post[:,14].mean():.3f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    # own-model (reported-scale) predictive
    torch.manual_seed(11)
    own = ReportingErrorSimulator(events, base=tsim, n_base=13)
    pred = own.simulate(post[:1000], subset="All")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pred["total"].numpy(),
              train_ev.numpy(), f"{args.name} -- TOTAL (reported)")
    pred_plot(axes[1], log_poly.numpy(), pred["poly"].numpy(),
              train_poly.numpy(), f"{args.name} -- SUBNATIONAL (reported)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{args.name}_metrics.txt", "w") as fh:
        fh.write(f"bank {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\nposterior means:\n")
        for k, pn in enumerate(NAMES):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} (sd {post[:, k].std():.3f})\n")
        fh.write("\n== own-model (reported) predictive ==\n")
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{args.name}_posterior.parquet")
    pd.DataFrame({"tensor": pred["poly"].numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{args.name}_predictive_poly.parquet")
    print("done:", args.name)


if __name__ == "__main__":
    main()
