"""Phase 11c -- is the recalibration gain real, or Monte Carlo noise?

The phase 11a/b baseline for npe_contam scored poly CRPS 0.0571 where the
published phase 3 table has 0.0540. Nothing about the posterior changed; only
the predictive draws (n_pred and CUDA-vs-CPU RNG) did. That 0.0031 gap is the
same size as the improvement the recalibration claims, so the claim is not
safe until the noise is measured.

Two different quantities are separated here:

  across-seed spread  of the baseline metric -- how much the number moves when
                      only the predictive draws change;
  paired delta        baseline minus corrected ON THE SAME DRAWS -- the actual
                      effect of the correction, which cancels that noise.

Only the paired delta supports a claim. It is reported per seed with its mean
and standard deviation, and the correction is refitted on train within each
seed so nothing leaks across replicates.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import crps_ensemble, randomized_pit, threshold_weighted_crps
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.robust_sim import ContaminatedSimulator, StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

BIG = np.log(100 + LOG_OFFSET)


def fit_scale(y, pred, mask):
    med = np.median(pred, axis=0)

    def obj(p):
        adj = med[None, :] + p[0] * (pred - med[None, :])
        return float(crps_ensemble(y[mask], adj[:, mask]).mean())

    r = minimize(obj, np.array([1.0]), method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 500})
    return float(r.x[0])


def score(y, pred, mask):
    yv, p = y[mask], pred[:, mask]
    q = randomized_pit(yv, p)
    big = yv > BIG
    return (float(crps_ensemble(yv, p).mean()),
            float(threshold_weighted_crps(yv, p).mean()),
            float(((q >= 0.05) & (q <= 0.95)).mean()),
            float((yv - np.median(p, axis=0))[big].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="npe_contam")
    ap.add_argument("--n-pred", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="*", default=[99, 7, 21, 404, 1234])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    tr_ev, te_ev = train_ev.numpy(), ~train_ev.numpy()
    tr_pl, te_pl = train_poly.numpy(), ~train_poly.numpy()

    base = MortalitySimulator(events, device=args.device)
    if args.model.startswith("npe_student"):
        sim, dim = StudentTSimulator(events, device=args.device), 13
    elif args.model.startswith("npe_contam"):
        sim, dim = ContaminatedSimulator(events, base=base, n_base=12), 14
    else:
        sim, dim = base, 12

    th = torch.tensor(np.array(pd.read_parquet(
        OUTPUT_DIR / f"phase2_{args.model}_posterior.parquet")["tensor"].tolist(),
        dtype=np.float32))

    rows = []
    for s in args.seeds:
        torch.manual_seed(s)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        pt, pp = o["total"].cpu().numpy(), o["poly"].cpu().numpy()
        c_ev = fit_scale(y_ev, pt, tr_ev)
        c_pl = fit_scale(y_pl, pp, tr_pl)
        m_ev, m_pl = np.median(pt, axis=0), np.median(pp, axis=0)
        pt2 = m_ev[None, :] + c_ev * (pt - m_ev[None, :])
        pp2 = m_pl[None, :] + c_pl * (pp - m_pl[None, :])
        b_ev, b_pl = score(y_ev, pt, te_ev), score(y_pl, pp, te_pl)
        a_ev, a_pl = score(y_ev, pt2, te_ev), score(y_pl, pp2, te_pl)
        rows.append(dict(seed=s, c_ev=c_ev, c_pl=c_pl,
                         ev_base=b_ev[0], ev_corr=a_ev[0],
                         pl_base=b_pl[0], pl_corr=a_pl[0],
                         pl_tw_base=b_pl[1], pl_tw_corr=a_pl[1],
                         pl_cov_base=b_pl[2], pl_cov_corr=a_pl[2],
                         pl_rb_base=b_pl[3], pl_rb_corr=a_pl[3]))
        print(f"seed {s:>5}: c=({c_ev:.3f},{c_pl:.3f})  "
              f"ev CRPS {b_ev[0]:.4f}->{a_ev[0]:.4f}  "
              f"poly CRPS {b_pl[0]:.4f}->{a_pl[0]:.4f}  "
              f"cov90 {b_pl[2]:.3f}->{a_pl[2]:.3f}", flush=True)

    d = pd.DataFrame(rows)
    print(f"\nacross-seed spread of the BASELINE (pure Monte Carlo noise):")
    print(f"  ev   CRPS  mean {d.ev_base.mean():.4f}  sd {d.ev_base.std():.4f}"
          f"  range [{d.ev_base.min():.4f}, {d.ev_base.max():.4f}]")
    print(f"  poly CRPS  mean {d.pl_base.mean():.4f}  sd {d.pl_base.std():.4f}"
          f"  range [{d.pl_base.min():.4f}, {d.pl_base.max():.4f}]")

    print(f"\nPAIRED effect of the scale correction (same draws):")
    for lab, b, a in [("ev CRPS", d.ev_base, d.ev_corr),
                      ("poly CRPS", d.pl_base, d.pl_corr),
                      ("poly twCRPS", d.pl_tw_base, d.pl_tw_corr),
                      ("poly resid_big", d.pl_rb_base, d.pl_rb_corr)]:
        delta = b - a
        rel = 100 * delta / b
        print(f"  {lab:<15} delta {delta.mean():+.5f} +- {delta.std():.5f}"
              f"   ({rel.mean():+.2f}% +- {rel.std():.2f}%)"
              f"   improves in {int((delta > 0).sum())}/{len(delta)} seeds")
    print(f"\n  fitted shrink c: ev {d.c_ev.mean():.3f}+-{d.c_ev.std():.3f}, "
          f"poly {d.c_pl.mean():.3f}+-{d.c_pl.std():.3f}")
    print(f"  poly cov90 {d.pl_cov_base.mean():.3f} -> {d.pl_cov_corr.mean():.3f}"
          f"  (nominal 0.90)")
    d.to_csv(OUTPUT_DIR / "phase11_recal_seeds.csv", index=False)
    print(f"\nwrote {OUTPUT_DIR / 'phase11_recal_seeds.csv'}")


if __name__ == "__main__":
    main()
