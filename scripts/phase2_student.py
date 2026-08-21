"""Phase 2 (iii-b) -- NPE with Student-t latent errors.

theta has 13 params: the base 12 + nu ~ U(2, 30) (degrees of freedom shared
by the event error and the local-field scale mixture; nu -> 30 ~ Gaussian).
Unlike the contamination channel, heavy tails change the LATENT errors, so a
fresh simulation bank is required (cache/simbank_t, resumable).

Usage: .venv/bin/python scripts/phase2_student.py [--bank-target 61440]
"""
import argparse
import hashlib
import json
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
                               UNIFORM_BOUNDS, resolve_train_device)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import NU_MAX, NU_MIN, StudentTPrior, StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

T_NAMES = PARAM_NAMES + ["nu"]
BANK_T = CACHE_DIR / "simbank_t"
BANK_SEED0 = 7000
TRAIN_SEED_OFFSET = 1_000_003
POSTERIOR_SEED = 12_345
STUDENT_PREDICTIVE_SEED = 11
GAUSSIAN_PREDICTIVE_SEED = 12


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--name", default="npe_student")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument(
        "--seed", type=int, default=0,
        help=("replicate seed; model initialisation uses this value, while "
              "the train/validation split and minibatch stream use a fixed "
              "offset. Evaluation seeds are fixed common random numbers"))
    args = ap.parse_args()

    events = load_events_cached()
    tsim = StudentTSimulator(events)
    layout_payload = {
        "event_ids": [int(e.event_id) for e in events],
        "event_names": [e.name for e in events],
        "event_flags": [e.flag for e in events],
        "polygons_per_event": [int(e.n_poly) for e in events],
    }
    layout_sha256 = hashlib.sha256(json.dumps(
        layout_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    # --- bank (resumable) ---
    simbank.build(args.bank_target, events, sim=tsim, prior=StudentTPrior(),
                  bank_dir=BANK_T, seed0=BANK_SEED0)
    bank = simbank.load(args.max_sims, bank_dir=BANK_T)
    n_bank = bank["theta"].shape[0]
    print(f"student-t bank: {n_bank} sims", flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev_mask[tsim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]

    bounds = {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}
    # NPEModel initialises parameters immediately, before train_npe gets an
    # opportunity to seed its split/minibatch generators.  Do not reset the
    # identical stream for training: that couples weight entries to split
    # indices.  train_npe consumes a distinct, reproducible stream for its
    # split followed by non-overlapping minibatch permutations.
    init_seed = int(args.seed)
    train_seed = int(args.seed) + TRAIN_SEED_OFFSET
    torch.manual_seed(init_seed)
    model = NPEModel(events, subset="Train", use_poly=True, dim=13,
                     transform=ParamTransform(13, bounds))
    t0 = time.time()
    hist = train_npe(model, bank["theta"], poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience,
                     seed=train_seed)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, best val {hist['best_val']:.4f}")
    checkpoint_meta = {
        "n_sims": n_bank, "variant": "t", "replicate_seed": args.seed,
        "seeds": {
            "bank_seed0": BANK_SEED0,
            "model_initialisation": init_seed,
            "split_and_minibatch_stream": train_seed,
            "posterior_sampling": POSTERIOR_SEED,
            "student_predictive": STUDENT_PREDICTIVE_SEED,
            "gaussian_control_predictive": GAUSSIAN_PREDICTIVE_SEED,
        },
        "rng_note": ("initialisation and training use distinct streams; "
                     "train_npe draws the split then minibatch permutations "
                     "sequentially from the recorded training stream"),
        "normalization": ("embedding and transformed-theta moments fitted "
                          "on the training partition only by train_npe"),
        "bank_dir": str(BANK_T), "bank_target": args.bank_target,
        "max_sims": args.max_sims,
        "data_layout_sha256": layout_sha256,
        "training_device": str(resolve_train_device()),
        "epochs_run": len(hist["train"]), "best_val": hist["best_val"],
        "train_minutes": train_time / 60,
    }
    save_model(model, args.name, meta=checkpoint_meta)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_loss.png", dpi=130)
    plt.close(fig)

    # --- condition on real data ---
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    torch.manual_seed(POSTERIOR_SEED)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    for k in range(13):
        ax = axes.ravel()[k]
        ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
        ax.set_title(T_NAMES[k], fontsize=9)
    for k in range(13, 16):
        axes.ravel()[k].axis("off")
    fig.suptitle(f"{args.name}: posterior marginals (real data), "
                 f"nu mean {post[:,12].mean():.1f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_posteriors.png", dpi=140)
    plt.close(fig)

    # --- posterior predictive: student-t simulator, and clean-Gaussian ---
    n_pred = min(1000, args.post_samples)
    pred_t = tsim.simulate(
        post[:n_pred], subset="All", seed=STUDENT_PREDICTIVE_SEED)
    base_sim = MortalitySimulator(events)
    pred_g = base_sim.simulate(
        post[:n_pred, :12], subset="All", seed=GAUSSIAN_PREDICTIVE_SEED)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    pred_plot(axes[0, 0], log_total.numpy(), pred_t["total"].numpy(),
              train_ev.numpy(), "Student-t predictive -- TOTAL")
    pred_plot(axes[0, 1], log_poly.numpy(), pred_t["poly"].numpy(),
              train_poly.numpy(), "Student-t predictive -- SUBNATIONAL")
    pred_plot(axes[1, 0], log_total.numpy(), pred_g["total"].numpy(),
              train_ev.numpy(), "Gaussian-errors predictive -- TOTAL")
    pred_plot(axes[1, 1], log_poly.numpy(), pred_g["poly"].numpy(),
              train_poly.numpy(), "Gaussian-errors predictive -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{args.name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase2_{args.name}_metrics.txt", "w") as fh:
        fh.write(f"bank {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}, replicate seed {args.seed}, "
                 f"init seed {init_seed}, train seed {train_seed}\n\n"
                 "posterior means:\n")
        for k, pn in enumerate(T_NAMES):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} (sd {post[:, k].std():.3f})\n")
        fh.write("\n== Student-t predictive ==\n")
        metrics_block(log_total.numpy(), pred_t["total"].numpy(),
                      train_ev.numpy(), "total / train", fh)
        metrics_block(log_total.numpy(), pred_t["total"].numpy(),
                      ~train_ev.numpy(), "total / test", fh)
        metrics_block(log_poly.numpy(), pred_t["poly"].numpy(),
                      train_poly.numpy(), "subnat / train", fh)
        metrics_block(log_poly.numpy(), pred_t["poly"].numpy(),
                      ~train_poly.numpy(), "subnat / test", fh)

    posterior_path = OUTPUT_DIR / f"phase2_{args.name}_posterior.parquet"
    poly_path = OUTPUT_DIR / f"phase2_{args.name}_predictive_poly.parquet"
    total_path = OUTPUT_DIR / f"phase2_{args.name}_predictive_total.parquet"
    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(posterior_path)
    pd.DataFrame({"tensor": pred_t["poly"].numpy().tolist()}).to_parquet(poly_path)
    pd.DataFrame({"tensor": pred_t["total"].numpy().tolist()}).to_parquet(total_path)
    if len(pred_t["poly"]) != len(pred_t["total"]):
        raise RuntimeError("saved polygon/total predictive row counts differ")
    # Both arrays come from the same simulator call on post[:n_pred], so row r
    # is the polygon and event-total view of exactly the same theta/noise draw.
    output_meta = {
        **checkpoint_meta,
        "posterior_draws": int(len(post)),
        "predictive_draws": int(n_pred),
        "predictive_subset": "All events in project order",
        "data_layout": layout_payload,
        "data_layout_sha256": layout_sha256,
        "predictive_row_alignment": (
            "polygon and total row r are from one StudentTSimulator call on "
            "posterior row r; GRF buffers reset by the recorded seed"),
        "posterior": {"path": str(posterior_path),
                      "sha256": _hash(posterior_path),
                      "shape": list(post.shape)},
        "predictive_poly": {"path": str(poly_path),
                            "sha256": _hash(poly_path),
                            "shape": list(pred_t["poly"].shape)},
        "predictive_total": {"path": str(total_path),
                             "sha256": _hash(total_path),
                             "shape": list(pred_t["total"].shape)},
    }
    (OUTPUT_DIR / f"phase2_{args.name}_meta.json").write_text(
        json.dumps(output_meta, indent=2))
    print("done:", args.name)


if __name__ == "__main__":
    main()
