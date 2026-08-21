"""Phase 13 -- zero-inflated polygon reporting as a MODEL fix (bank + NPE + eval).

Phase 12 repaired the missing zeros post hoc: a size-dependent zero channel
applied to the predictive, with the posterior untouched. That improved poly
CRPS ~10% and the zero Brier ~13%, but it cannot let the model re-allocate --
sigma/tau stay inflated because they were fitted without the channel.

This script builds the channel into the simulator (npe_oddrin/zipoly.py), so
pi and lam are inferred jointly with the 12 base parameters:

    P(reported 0) = pi / (1 + y / lam)      pi ~ U(0,1), lam ~ U(0.5, 30)

Pipeline: build cache/simbank_zipoly -> train the 14-parameter NPE -> posterior
on the real observation -> posterior predictive over all 170 events -> the same
metrics as phase 5 plus the zero diagnostics from phase 11e/12.

The comparison that matters is against `npe_subnat` (same base model, no
channel) and against `npe_subnat_shrink_zi` (the post-hoc version). If the
model fix works, tau should fall relative to npe_subnat's 1.786 -- that would
be the channel doing the job the inflated local field was doing.

Usage (pod):
    python scripts/phase13_zipoly.py --bank-target 61440 --device cuda
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import crps_ensemble, metrics_block, pred_plot, randomized_pit
from npe_oddrin import simbank
from npe_oddrin.config import (CACHE_DIR, LOG_OFFSET, OUTPUT_DIR, PARAM_NAMES,
                               UNIFORM_BOUNDS)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.simulator import MortalitySimulator
from npe_oddrin.zipoly import (LAM_HI, LAM_LO, PI_HI, PI_LO,
                               ZeroInflatedPolyPrior, ZeroInflatedPolySimulator)

BIG = np.log(100 + LOG_OFFSET)


def to_counts(v):
    return np.rint(np.exp(v) - LOG_OFFSET).clip(min=0)


def zero_report(y, pred, mask, fh=None):
    """P(zero) reliability + Brier, the phase 11e/12 defect measure."""
    yc, pc = to_counts(y[mask]), to_counts(pred[:, mask])
    p0 = (pc < 0.5).mean(axis=0)
    obs0 = (yc < 0.5).astype(float)
    brier = float(((p0 - obs0) ** 2).mean())
    lines = [f"  zero Brier {brier:.4f}   non-zero predicted "
             f"{float((pc >= 0.5).sum(axis=1).mean()):.1f} vs observed "
             f"{int((yc >= 0.5).sum())}"]
    err, tot = 0.0, 0
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        m = (p0 >= lo) & (p0 < hi)
        if m.sum() >= 3:
            lines.append(f"    P(zero) in [{lo:.1f},{hi:.1f}): n={int(m.sum()):4d} "
                         f"predicted {p0[m].mean():.3f}  observed {obs0[m].mean():.3f}")
            err += m.sum() * abs(p0[m].mean() - obs0[m].mean()); tot += m.sum()
    lines.append(f"  calibration error {err / max(tot,1):.4f}")
    for l in lines:
        print(l, flush=True)
        if fh:
            fh.write(l + "\n")
    return brier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-target", type=int, default=61440)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--post-samples", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="npe_zipoly")
    ap.add_argument("--fixed-lam", type=float, default=None,
                    help="pin the suppression scale (13 params) instead of "
                         "inferring it; 6.42 is the phase 12 post-hoc optimum")
    args = ap.parse_args()
    name = args.name
    dim = 13 if args.fixed_lam is not None else 14
    names = PARAM_NAMES + ["pi_zi"] + ([] if args.fixed_lam is not None
                                       else ["lam_zi"])

    events = load_events_cached()
    sim = ZeroInflatedPolySimulator(
        events, base=MortalitySimulator(events, device=args.device), n_base=12,
        lam_fixed=args.fixed_lam)
    prior = ZeroInflatedPolyPrior(fixed_lam=args.fixed_lam)

    bank_dir = CACHE_DIR / ("simbank_zipoly" if args.fixed_lam is None
                            else f"simbank_zipoly_lam{args.fixed_lam:g}")
    t0 = time.time()
    simbank.build(args.bank_target, events, sim=sim, prior=prior,
                  bank_dir=bank_dir,
                  seed0=51000 if args.fixed_lam is None else 52000,
                  batch=args.batch)
    bank = simbank.load(bank_dir=bank_dir)
    n_bank = bank["theta"].shape[0]
    print(f"bank: {n_bank} sims in {(time.time()-t0)/60:.1f} min", flush=True)

    train_ev_mask = torch.tensor([e.flag == "Train" for e in events])
    poly_is_train = train_ev_mask[sim.poly_event_index("All")]
    poly_x = bank["poly"][:, poly_is_train]
    event_x = bank["total"][:, train_ev_mask]

    bounds = {**UNIFORM_BOUNDS, 12: (PI_LO, PI_HI)}
    if args.fixed_lam is None:
        bounds[13] = (LAM_LO, LAM_HI)
    torch.manual_seed(args.seed)
    model = NPEModel(events, subset="Train", use_poly=True, dim=dim,
                     transform=ParamTransform(dim, bounds))
    t1 = time.time()
    hist = train_npe(model, bank["theta"], poly_x, event_x,
                     max_epochs=args.epochs, patience=args.patience,
                     seed=args.seed)
    train_time = time.time() - t1
    print(f"trained in {train_time/60:.1f} min, best val {hist['best_val']:.4f}",
          flush=True)
    save_model(model, name, meta={"n_sims": n_bank, "seed": args.seed,
                                  "best_val": hist["best_val"],
                                  "train_minutes": train_time / 60})

    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    post = model.sample(args.post_samples,
                        log_poly[train_poly][None, :],
                        log_total[train_ev][None, :])

    print("\nposterior means:", flush=True)
    for k, pn in enumerate(names):
        print(f"  {pn:22s} {post[:, k].mean():+.3f}  (sd {post[:, k].std():.3f})",
              flush=True)

    torch.manual_seed(11)
    n_pred = min(2000, args.post_samples)
    pred = sim.simulate(post[:n_pred], subset="All")
    pt, pp = pred["total"].numpy(), pred["poly"].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], log_total.numpy(), pt, train_ev.numpy(),
              f"{name} -- TOTAL mortality")
    pred_plot(axes[1], log_poly.numpy(), pp, train_poly.numpy(),
              f"{name} -- SUBNATIONAL mortality")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase2_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    te_ev, te_pl = ~train_ev.numpy(), ~train_poly.numpy()
    with open(OUTPUT_DIR / f"phase2_{name}_metrics.txt", "w") as fh:
        fh.write(f"bank {n_bank}, train {train_time/60:.1f} min, "
                 f"best val {hist['best_val']:.4f}\n\n")
        for k, pn in enumerate(names):
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} "
                     f"(sd {post[:, k].std():.3f})\n")
        fh.write("\n")
        metrics_block(y_ev, pt, te_ev, "total / test events", fh)
        metrics_block(y_pl, pp, te_pl, "subnat / test polygons", fh)
        fh.write("\nzero diagnostics (test polygons)\n")
        print("\nzero diagnostics (test polygons)", flush=True)
        zero_report(y_pl, pp, te_pl, fh)

    q = randomized_pit(y_pl[te_pl], pp[:, te_pl])
    print(f"\nTEST poly CRPS {crps_ensemble(y_pl[te_pl], pp[:, te_pl]).mean():.4f}"
          f"  cov90 {((q >= 0.05) & (q <= 0.95)).mean():.3f}", flush=True)
    qe = randomized_pit(y_ev[te_ev], pt[:, te_ev])
    print(f"TEST ev   CRPS {crps_ensemble(y_ev[te_ev], pt[:, te_ev]).mean():.4f}"
          f"  cov90 {((qe >= 0.05) & (qe <= 0.95)).mean():.3f}", flush=True)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase2_{name}_posterior.parquet")
    print("saved", name)


if __name__ == "__main__":
    main()
