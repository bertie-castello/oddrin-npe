"""Phase 11d -- is the "large-event bias" real, or an artefact of selecting on
the outcome?

`resid_big` is mean(y - predictive median) over the dimensions where the
REALISED y exceeded log(110). Selecting on the outcome guarantees a positive
value even for a perfectly calibrated forecast: conditioning on "y came out
large" preferentially picks dimensions where the draw landed above its own
median. `_common.tail_diagnostics` says exactly this and asks for the statistic
to be calibrated against a simulated selected-null rather than against zero.
That calibration has not been done in this project, and every phase has read
resid_big as if 0 were its null.

This script supplies it. Under the model's own predictive, draw one
pseudo-observation per dimension, apply the identical y > log(110) selection,
and recompute resid_big. Repeating gives the null distribution of the statistic
for a forecast that is calibrated BY CONSTRUCTION. The real resid_big is then
placed in that null.

Also reported, for contrast, is the forecast-selected diagnostic
(`tail_diagnostics`): the top 10% of dimensions by PREDICTED median, whose
randomized PITs are uniform under calibration with no selection effect. That is
the honest large-event check.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import crps_ensemble, tail_diagnostics
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.robust_sim import ContaminatedSimulator, StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

BIG = np.log(100 + LOG_OFFSET)


def resid_big(y, pred, med=None):
    med = np.median(pred, axis=0) if med is None else med
    big = y > BIG
    return (float((y - med)[big].mean()) if big.any() else np.nan,
            int(big.sum()))


def null_resid_big(pred, n_rep=1000, seed=0):
    """resid_big under pseudo-observations drawn from the forecast itself."""
    rng = np.random.default_rng(seed)
    S, D = pred.shape
    med = np.median(pred, axis=0)
    out, ns = [], []
    for _ in range(n_rep):
        ys = pred[rng.integers(0, S, size=D), np.arange(D)]
        v, n = resid_big(ys, pred, med)
        if not np.isnan(v):
            out.append(v); ns.append(n)
    return np.array(out), np.array(ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["npe_contam", "npe_student"])
    ap.add_argument("--n-pred", type=int, default=2000)
    ap.add_argument("--n-rep", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    te_ev, te_pl = ~train_ev.numpy(), ~train_poly.numpy()

    base = MortalitySimulator(events, device=args.device)
    stt = StudentTSimulator(events, device=args.device)

    for name in args.models:
        if name.startswith("npe_student"):
            sim, dim = stt, 13
        elif name.startswith("npe_contam"):
            sim, dim = ContaminatedSimulator(events, base=base, n_base=12), 14
        else:
            sim, dim = base, 12
        th = torch.tensor(np.array(pd.read_parquet(
            OUTPUT_DIR / f"phase2_{name}_posterior.parquet")["tensor"].tolist(),
            dtype=np.float32))
        torch.manual_seed(args.seed)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        pt, pp = o["total"].cpu().numpy(), o["poly"].cpu().numpy()

        print(f"\n=== {name} (test set) ===", flush=True)
        for tag, y, p, m in [("event", y_ev, pt, te_ev), ("poly", y_pl, pp, te_pl)]:
            yv, pv = y[m], p[:, m]
            obs, n_big = resid_big(yv, pv)
            null, nn = null_resid_big(pv, args.n_rep, seed=args.seed)
            q = float((null < obs).mean())
            print(f"  {tag:<6} resid_big = {obs:+.3f}  on {n_big} of {m.sum()} dims")
            print(f"         selected-NULL for a calibrated forecast: "
                  f"mean {null.mean():+.3f}  sd {null.std():.3f}  "
                  f"90% [{np.quantile(null,0.05):+.3f}, {np.quantile(null,0.95):+.3f}]")
            print(f"         observed sits at quantile {q:.3f} of the null "
                  f"-> {'EXCEEDS null' if q > 0.95 else 'within null range'}")
            td = tail_diagnostics(yv, pv)
            print(f"         forecast-selected top-10% (no outcome selection): "
                  f"resid {td['risk10_resid']:+.3f}  PIT mean "
                  f"{td['risk10_pit_mean']:.3f} (0.5 = calibrated)  "
                  f"PIT>0.95 {td['risk10_pit_gt95']:.3f} (0.05 nominal)")


if __name__ == "__main__":
    main()
