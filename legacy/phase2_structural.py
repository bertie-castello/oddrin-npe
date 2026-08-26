"""Phase 2 (structural fixes) -- the three post-ablation candidates, all on
the Student-t base with ONE extra parameter each:

  --variant magx  : b_MagX * std(Mw_h) * max(I-7, 0)   (mag x intensity core)
  --variant robit : Student-t fragility link, df nu_link ~ U(2, 30)
  --variant pool  : eps scale = sigma * exp(gamma_mag * std(max Mw_e))

Each needs its own bank (cache/simbank_<variant>, resumable).

Usage: .venv/bin/python legacy/phase2_structural.py --variant magx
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
from npe_oddrin.robust_sim import (NU_MAX, NU_MIN, ExtraParamPrior,
                                   MagXSimulator, PooledScaleSimulator,
                                   RobitSimulator)

VARIANTS = {
    # name -> (simulator cls, extra-param name, prior kind, prior args, bounds13)
    "magx": (MagXSimulator, "b_MagX", "laplace", (0.0, 0.2), None),
    "robit": (RobitSimulator, "nu_link", "uniform", (2.0, 30.0), (2.0, 30.0)),
    "pool": (PooledScaleSimulator, "gamma_mag", "laplace", (0.0, 0.2), None),
}
VARIANT_BANK_SEEDS = {"magx": 13100, "robit": 13200, "pool": 13300}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    args = ap.parse_args()
    sim_cls, pname, pkind, pargs, bounds13 = VARIANTS[args.variant]
    name = f"npe_{args.variant}"
    names = PARAM_NAMES + ["nu", pname]

    events = load_events_cached()
    sim = sim_cls(events)
    prior = ExtraParamPrior(pkind, *pargs)

    bank_dir = CACHE_DIR / f"simbank_{args.variant}"
    simbank.build(args.bank_target, events, sim=sim, prior=prior,
                  bank_dir=bank_dir, seed0=VARIANT_BANK_SEEDS[args.variant])
    bank = simbank.load(bank_dir=bank_dir)
    n_bank = bank["theta"].shape[0]
    print(f"{args.variant} bank: {n_bank} sims", flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev_mask[sim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]

    bounds = {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}
    if bounds13 is not None:
        bounds[13] = bounds13
    model = NPEModel(events, subset="Train", use_poly=True, dim=14,
                     transform=ParamTransform(14, bounds))
    t0 = time.time()
    hist = train_npe(model, bank["theta"], poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f}")
    save_model(model, name, meta={
        "n_sims": n_bank,
        "bank_seed0": VARIANT_BANK_SEEDS[args.variant],
    })

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{name}_loss.png", dpi=130)
    plt.close(fig)

    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    for k in range(14):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(names[k], fontsize=9)
    axes.ravel()[14].axis("off"); axes.ravel()[15].axis("off")
    fig.suptitle(f"{name}: posterior (real data); nu {post[:,12].mean():.1f}, "
                 f"{pname} {post[:,13].mean():+.3f} (sd {post[:,13].std():.3f})")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_posteriors.png", dpi=140)
    plt.close(fig)

    torch.manual_seed(11)
    pred = sim.simulate(post[:1000], subset="All")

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
