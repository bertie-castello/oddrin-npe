"""Phase 11 -- post-hoc predictive recalibration for large-event bias and CRPS.

Motivation. The phase 3 table shows a clean bias<->sharpness frontier and
nothing on both axes: npe_student is sharp but biased on large observations
(ev/poly resid_big +1.02/+1.29), npe_mmdw has almost no large-event bias
(-0.04/+0.79) but roughly 2.4x the CRPS. Every attempt so far moved along that
frontier by changing the SIMULATOR. This phase does not touch the model: it
corrects the predictive distribution itself.

Two properties of the fitted posterior motivate the correction family:

  * tau is inflated (1.786 against ABC-SMC's 0.921, and phase 8 showed it rails
    against whatever bound it is given). An inflated local field makes the
    predictive over-dispersed, which costs CRPS directly.
  * the bias is size-dependent: the mean residual is small but resid_big is
    strongly positive, so large predicted values are systematically too low.

So the correction rescales spread and shifts the location as a function of the
PREDICTED size -- never the observation:

    s' = m + a + b*(m - mbar) + c*(s - m)

with m the predictive median of that dimension, mbar a constant fixed on train.
(a, b, c) minimise mean train CRPS. Nested variants (shift only; shift+slope;
full) show which term does the work. A `tail` variant adds a separate shift for
the top tercile of m, since the bias is concentrated there.

Also fitted: a MIXTURE over models, weights chosen on train CRPS. Pooling
predictive samples is not the same as averaging their CRPS and can beat every
component.

Discipline: every parameter (a, b, c, mbar, tercile cut, mixture weights) is
fitted on TRAIN dimensions only and applied unchanged to TEST. The reported
test numbers are therefore out-of-sample. Fitting on train and scoring on train
is also printed, so overfitting is visible rather than assumed.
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

from _common import crps_ensemble, randomized_pit
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.robust_sim import ContaminatedSimulator, StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

BIG = np.log(100 + LOG_OFFSET)


def metrics(y, pred, mask):
    """CRPS / coverage / large-observation bias on a subset of dimensions."""
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > BIG
    out = {"crps": float(crps_ensemble(yv, p).mean()),
           "cov90": float(((q >= 0.05) & (q <= 0.95)).mean()),
           "resid_mean": float((yv - med).mean())}
    out["resid_big"] = float((yv - med)[big].mean()) if big.any() else np.nan
    return out


# ---------------------------------------------------------------------------
# the correction family
# ---------------------------------------------------------------------------
def correct(pred, med, params, mbar, hi=None):
    """s' = m + a + b (m - mbar) + [d if m in top tercile] + c (s - m)."""
    a, b, c = params[0], params[1], params[2]
    shift = a + b * (med - mbar)
    if hi is not None:
        shift = shift + params[3] * hi
    return med[None, :] + shift[None, :] + c * (pred - med[None, :])


def fit_correction(y, pred, mask, n_par, mbar, hi_all=None):
    med = np.median(pred, axis=0)
    hi = None if hi_all is None else hi_all
    x0 = np.array([0.0, 0.0, 1.0, 0.0])[:n_par]

    def obj(p):
        full = np.array([p[0] if n_par > 0 else 0.0,
                         p[1] if n_par > 1 else 0.0,
                         p[2] if n_par > 2 else 1.0,
                         p[3] if n_par > 3 else 0.0])
        adj = correct(pred, med, full, mbar, hi)
        return float(crps_ensemble(y[mask], adj[:, mask]).mean())

    r = minimize(obj, x0, method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    p = np.array([r.x[0] if n_par > 0 else 0.0,
                  r.x[1] if n_par > 1 else 0.0,
                  r.x[2] if n_par > 2 else 1.0,
                  r.x[3] if n_par > 3 else 0.0])
    return p, float(r.fun)


def simplex_grid(k, step=0.1):
    """All weight vectors on the k-simplex with the given step."""
    n = int(round(1 / step))
    def rec(k, left):
        if k == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in rec(k - 1, left - i):
                yield (i,) + rest
    return [np.array(w) / n for w in rec(k, n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    default=["npe_student", "npe_contam", "npe_subnat"])
    ap.add_argument("--n-pred", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    tr_ev, te_ev = train_ev.numpy(), ~train_ev.numpy()
    tr_pl, te_pl = train_poly.numpy(), ~train_poly.numpy()

    base = MortalitySimulator(events, device=args.device)
    stt = StudentTSimulator(events, device=args.device)
    reg = [("npe_student", stt, 13),
           ("npe_contam", ContaminatedSimulator(events, base=base, n_base=12), 14),
           ("", base, 12)]

    def pick(name):
        for pre, s, d in reg:
            if name.startswith(pre):
                return s, d
        raise KeyError(name)

    preds = {}
    for name in args.models:
        f = OUTPUT_DIR / f"phase2_{name}_posterior.parquet"
        if not f.exists():
            print(f"! missing {f}, skipping {name}")
            continue
        th = torch.tensor(np.array(pd.read_parquet(f)["tensor"].tolist(),
                                   dtype=np.float32))
        sim, dim = pick(name)
        torch.manual_seed(args.seed)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        preds[name] = (o["total"].cpu().numpy(), o["poly"].cpu().numpy())
        print(f"{name}: predictive {preds[name][0].shape[0]} draws", flush=True)

    rows = []

    def record(label, pt, pp):
        r = {"model": label}
        for tag, y, p, tr, te in [("ev", y_ev, pt, tr_ev, te_ev),
                                  ("poly", y_pl, pp, tr_pl, te_pl)]:
            mte = metrics(y, p, te)
            mtr = metrics(y, p, tr)
            r.update({f"{tag}_{k}": v for k, v in mte.items()})
            r[f"{tag}_crps_train"] = mtr["crps"]
        rows.append(r)
        print(f"  {label:<26} ev CRPS {r['ev_crps']:.4f} resid_big "
              f"{r['ev_resid_big']:+.2f} | poly CRPS {r['poly_crps']:.4f} "
              f"resid_big {r['poly_resid_big']:+.2f} cov90 {r['poly_cov90']:.3f}",
              flush=True)

    VARIANTS = [("shift", 1), ("affine", 2), ("affine+scale", 3), ("tail", 4)]

    print("\n=== baselines and corrections (test set) ===", flush=True)
    fitted = {}
    for name, (pt, pp) in preds.items():
        record(name, pt, pp)
        med_ev, med_pl = np.median(pt, axis=0), np.median(pp, axis=0)
        mbar_ev = float(med_ev[tr_ev].mean())
        mbar_pl = float(med_pl[tr_pl].mean())
        cut_ev = float(np.quantile(med_ev[tr_ev], 2 / 3))
        cut_pl = float(np.quantile(med_pl[tr_pl], 2 / 3))
        hi_ev = (med_ev > cut_ev).astype(float)
        hi_pl = (med_pl > cut_pl).astype(float)
        for label, npar in VARIANTS:
            p_ev, _ = fit_correction(y_ev, pt, tr_ev, npar, mbar_ev, hi_ev)
            p_pl, _ = fit_correction(y_pl, pp, tr_pl, npar, mbar_pl, hi_pl)
            pt2 = correct(pt, med_ev, p_ev, mbar_ev, hi_ev)
            pp2 = correct(pp, med_pl, p_pl, mbar_pl, hi_pl)
            record(f"{name} +{label}", pt2, pp2)
            fitted[(name, label)] = (p_ev, p_pl)
            if label == "affine+scale":
                print(f"      fitted ev (a,b,c)=({p_ev[0]:+.3f},{p_ev[1]:+.3f},"
                      f"{p_ev[2]:.3f})  poly=({p_pl[0]:+.3f},{p_pl[1]:+.3f},"
                      f"{p_pl[2]:.3f})", flush=True)

    # ---- mixture over models, weights on train CRPS ------------------------
    if len(preds) > 1:
        names = list(preds)
        print("\n=== mixture (weights fitted on train CRPS) ===", flush=True)
        rng = np.random.default_rng(0)
        best, best_w = None, None
        for w in simplex_grid(len(names), 0.1):
            if w.sum() <= 0:
                continue
            pts, pps = [], []
            for wi, nm in zip(w, names):
                k = int(round(wi * args.n_pred))
                if k == 0:
                    continue
                idx = rng.choice(preds[nm][0].shape[0], k, replace=False)
                pts.append(preds[nm][0][idx]); pps.append(preds[nm][1][idx])
            pt = np.concatenate(pts); pp = np.concatenate(pps)
            s = (crps_ensemble(y_ev[tr_ev], pt[:, tr_ev]).mean()
                 + 10 * crps_ensemble(y_pl[tr_pl], pp[:, tr_pl]).mean())
            if best is None or s < best:
                best, best_w, keep = s, w, (pt, pp)
        print("  weights " + ", ".join(f"{n}={v:.1f}" for n, v in
                                       zip(names, best_w)), flush=True)
        record("mixture", *keep)
        pt, pp = keep
        med_ev, med_pl = np.median(pt, axis=0), np.median(pp, axis=0)
        mbar_ev, mbar_pl = float(med_ev[tr_ev].mean()), float(med_pl[tr_pl].mean())
        hi_ev = (med_ev > np.quantile(med_ev[tr_ev], 2 / 3)).astype(float)
        hi_pl = (med_pl > np.quantile(med_pl[tr_pl], 2 / 3)).astype(float)
        for label, npar in VARIANTS[2:]:
            p_ev, _ = fit_correction(y_ev, pt, tr_ev, npar, mbar_ev, hi_ev)
            p_pl, _ = fit_correction(y_pl, pp, tr_pl, npar, mbar_pl, hi_pl)
            record(f"mixture +{label}",
                   correct(pt, med_ev, p_ev, mbar_ev, hi_ev),
                   correct(pp, med_pl, p_pl, mbar_pl, hi_pl))

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase11_recal_metrics.csv", index=False)
    print("\n=== summary (TEST) ===")
    cols = ["model", "ev_crps", "ev_resid_big", "poly_crps", "poly_resid_big",
            "poly_cov90", "poly_crps_train"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUTPUT_DIR / 'phase11_recal_metrics.csv'}")


if __name__ == "__main__":
    main()
