"""Phase 4 -- train the multivariate NPE (19 params) on cache/simbank_multi.

Mirrors phase2_train.py, so the numbers are directly comparable to the
univariate table, with three differences forced by the joint model:

  1. theta is 19-dim, so the flow's bounded-support transform uses
     MULTI_UNIFORM_BOUNDS (all 11 uniform dims, not 4);
  2. conditioning uses MultiEmbedding -- impact-typed polygon tokens, the
     `usable` mask, and 3 masked totals channels per event;
  3. metrics are reported per impact type, since mortality is the channel we
     care about comparing and buildings is only observable on 57 events.

Usage (bank lives on the GPU pod):
    python scripts/phase4_train.py --max-sims 61440
    python scripts/phase4_train.py --name npe_multi --epochs 300

Artifacts: cache/<name>.pt, outputs/phase4_<name>_*.png / .txt / .parquet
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
from npe_oddrin.config import (CACHE_DIR, MULTI_PARAM_NAMES,
                               MULTI_T_PARAM_NAMES, MULTI_T_UNIFORM_BOUNDS,
                               MULTI_UNIFORM_BOUNDS, N_PARAMS_MULTI,
                               N_PARAMS_MULTI_T, OUTPUT_DIR, THETA_REF_MULTI,
                               THETA_REF_MULTI_T)
from npe_oddrin.data import (IMPACT_TYPES, load_events_cached,
                             load_multi_impacts_cached, multi_event_totals,
                             multi_observed_vectors)
from npe_oddrin.embedding import MultiEmbedding
from npe_oddrin.flows import ParamTransform
from npe_oddrin.multisim import (MultiImpactSimulator,
                                 MultiStudentTSimulator)
from npe_oddrin.npe import NPEModel, save_model, train_npe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--name", default="npe_multi")
    ap.add_argument("--bank-dir", default=None)
    ap.add_argument("--variant", choices=["multi", "multi_t"], default=None,
                    help="default: inferred from the bank's theta width "
                         "(19 = Gaussian joint, 20 = Student-t joint)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = args.name
    bank_dir = args.bank_dir or (
        CACHE_DIR / ("simbank_multi_t" if args.variant == "multi_t"
                     else "simbank_multi"))

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    bank = simbank.load(args.max_sims, bank_dir=bank_dir)
    n_bank, dim = bank["theta"].shape
    assert dim in (N_PARAMS_MULTI, N_PARAMS_MULTI_T), (
        f"bank theta has {dim} columns, expected {N_PARAMS_MULTI} (Gaussian "
        f"joint) or {N_PARAMS_MULTI_T} (Student-t joint)")
    is_t = dim == N_PARAMS_MULTI_T
    PARAM_NAMES = MULTI_T_PARAM_NAMES if is_t else MULTI_PARAM_NAMES
    BOUNDS = MULTI_T_UNIFORM_BOUNDS if is_t else MULTI_UNIFORM_BOUNDS
    THETA_REF = THETA_REF_MULTI_T if is_t else THETA_REF_MULTI
    print(f"bank: {n_bank} sims x {dim} params from {bank_dir} "
          f"({'Student-t' if is_t else 'Gaussian'} joint model)")

    SimCls = MultiStudentTSimulator if is_t else MultiImpactSimulator
    sim = SimCls(events, multi)
    _, avail = multi_event_totals(events, multi)
    obs = multi_observed_vectors(multi)

    # --- conditioning set: Train-event columns only -------------------------
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev[sim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]                 # (N, D_train)
    event_x = bank["total"][:, train_ev, :]                 # (N, E_train, 3)

    emb = MultiEmbedding(events, multi, avail, subset="Train")
    n_tok = int(emb.keep_poly.sum())
    print(f"conditioning on {poly_x.shape[1]} train columns "
          f"({n_tok} usable tokens) + {event_x.shape[1]} events x 3 totals")
    for k, ty in enumerate(IMPACT_TYPES):
        m = (obs["impact_index"] == k) & obs["train"] & obs["usable"]
        print(f"    {ty:13s} {int(m.sum()):5d} usable train observations")

    transform = ParamTransform(dim, BOUNDS)
    torch.manual_seed(args.seed)
    model = NPEModel(events, subset="Train", dim=dim,
                     transform=transform, embedding=emb)

    t0 = time.time()
    hist = train_npe(model, bank["theta"], poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience,
                     seed=args.seed)
    train_time = time.time() - t0
    print(f"training done in {train_time/60:.1f} min, "
          f"best val {hist['best_val']:.4f} "
          f"(n_sims={n_bank}, seed={args.seed}, epochs_run={len(hist['train'])})")
    save_model(model, name, meta={"n_sims": n_bank,
                                  "target": "multi_t" if is_t else "multi",
                                  "seed": args.seed,
                                  "epochs_run": len(hist["train"]),
                                  "best_val": hist["best_val"],
                                  "train_minutes": train_time / 60})

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("-log q(theta|x)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"phase4_{name}_loss.png", dpi=130)
    plt.close(fig)

    # --- observations -------------------------------------------------------
    log_tot_obs, _ = multi_event_totals(events, multi)      # (E, 3)
    x_o_poly = obs["log_obs"][obs["train"]][None, :]
    x_o_event = log_tot_obs[train_ev][None, :, :]

    # --- control: simulated observation at THETA_REF_MULTI ------------------
    torch.manual_seed(123)
    simc = sim.simulate(THETA_REF, subset="Train")
    post_ctrl = model.sample(args.post_samples, simc["poly"], simc["total"])
    post_real = model.sample(args.post_samples, x_o_poly, x_o_event)

    fig, axes = plt.subplots(4, 5, figsize=(17, 10))
    for k, ax in enumerate(axes.ravel()):
        if k >= dim:
            ax.axis("off"); continue
        ax.hist(post_ctrl[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="simulated x_o (control)")
        ax.hist(post_real[:, k].numpy(), bins=40, alpha=0.55, density=True,
                label="real x_o")
        ax.axvline(THETA_REF[k].item(), color="k", ls="--", lw=1)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"{name}: posterior marginals "
                 f"(dashed = theta_ref, true for the control)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{name}_posteriors.png", dpi=140)
    plt.close(fig)

    # --- posterior predictive over all 170 events ---------------------------
    torch.manual_seed(11)
    n_pred = min(1000, args.post_samples)
    pred = sim.simulate(post_real[:n_pred], subset="All")
    pred_pol = pred["poly"].numpy()
    pred_tot = pred["total"].numpy()                        # (S, E, 3)

    y = obs["log_obs"].numpy()
    tr_poly = obs["train"].numpy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for k, ty in enumerate(IMPACT_TYPES):
        m = ((obs["impact_index"] == k) & obs["usable"]).numpy()
        pred_plot(axes[k], y[m], pred_pol[:, m], tr_poly[m], f"{name} -- {ty}")
        axes[k].set_xlabel(f"Observed {ty}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase4_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / f"phase4_{name}_metrics.txt", "w") as fh:
        fh.write(f"bank sims {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\n")
        fh.write("posterior means (real x_o) vs control vs theta_ref_multi:\n")
        for k, pn in enumerate(PARAM_NAMES):
            fh.write(f"  {pn:22s} real {post_real[:, k].mean():+.3f} "
                     f"(sd {post_real[:, k].std():.3f})   "
                     f"ctrl {post_ctrl[:, k].mean():+.3f} "
                     f"(sd {post_ctrl[:, k].std():.3f})   "
                     f"ref {THETA_REF[k]:+.3f}\n")
        fh.write("\n")
        for k, ty in enumerate(IMPACT_TYPES):
            base = ((obs["impact_index"] == k) & obs["usable"]).numpy()
            for split, lab in ((tr_poly, "train"), (~tr_poly, "test")):
                m = base & split
                if m.any():
                    metrics_block(y, pred_pol, m, f"{ty} / {lab} polygons", fh)
            av = avail[:, k].numpy()
            for split, lab in ((train_ev.numpy(), "train"),
                               (~train_ev.numpy(), "test")):
                m = av & split
                if m.any():
                    metrics_block(log_tot_obs[:, k].numpy(), pred_tot[:, :, k],
                                  m, f"{ty} / {lab} event totals", fh)

    pd.DataFrame({"tensor": post_real.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pred_pol.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{name}_predictive_poly.parquet")
    pd.DataFrame({"tensor": pred_tot.reshape(len(pred_tot), -1).tolist()}).to_parquet(
        OUTPUT_DIR / f"phase4_{name}_predictive_total.parquet")
    print("saved model + outputs under name", name)


if __name__ == "__main__":
    main()
