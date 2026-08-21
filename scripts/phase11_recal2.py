"""Phase 11b -- tail-weighted recalibration: can CRPS and large-event bias
improve together?

Phase 11a fitted the predictive correction to minimise mean CRPS and found the
optimum wants a NEGATIVE size slope (b ~ -0.08 to -0.20): it lowers large
predictions. That improves CRPS (poly 0.0571 -> 0.0520) and makes the
large-observation bias worse. The reason is visible in the earlier pooled
screen: the model over-predicts the bulk (mostly zero polygons) and
under-predicts the tail, and mean CRPS is dominated by the bulk, so the
mean-optimal correction trades the tail away.

This script changes the objective rather than the family. `threshold_weighted_crps`
(already in _common.py) is CRPS after v(z) = max(z - u, 0) with
u = log(100 + 10), which is a PROPER score that ignores everything below 100
deaths. Fitting to it asks for the best tail forecast rather than the best
average one.

Correction families, all fitted on TRAIN dimensions and applied to TEST:

  scale         s' = m + c (s - m)                      1 param
  affine+scale  s' = m + a + b (m - mbar) + c (s - m)   3 params
  strat3        separate (a_g, c_g) per tercile of the predicted median,
                cut points fixed on train                6 params

strat3 is the family the diagnosis calls for: it can sharpen and lower the
bulk while shifting the tail up, which no single affine map can do.

Caveat carried from `_common.tail_diagnostics`: `resid_big` conditions on the
realised observation and so is a DESCRIPTIVE statistic with selection bias, not
a proper test. It is reported because it is the project's historical bias
metric; twCRPS is the score to judge on.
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
G = 3


def metrics(y, pred, mask):
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > BIG
    return {"crps": float(crps_ensemble(yv, p).mean()),
            "twcrps": float(threshold_weighted_crps(yv, p).mean()),
            "cov90": float(((q >= 0.05) & (q <= 0.95)).mean()),
            "resid_big": float((yv - med)[big].mean()) if big.any() else np.nan}


def groups(med, mask):
    """Tercile of the predicted median, cut points fixed on the train mask."""
    qs = np.quantile(med[mask], [1 / 3, 2 / 3])
    return np.digitize(med, qs)


def apply_corr(pred, med, kind, p, mbar, grp):
    if kind == "scale":
        return med[None, :] + p[0] * (pred - med[None, :])
    if kind == "affine+scale":
        return (med[None, :] + (p[0] + p[1] * (med - mbar))[None, :]
                + p[2] * (pred - med[None, :]))
    a, c = p[:G], p[G:]
    return med[None, :] + a[grp][None, :] + c[grp][None, :] * (pred - med[None, :])


X0 = {"scale": np.array([1.0]),
      "affine+scale": np.array([0.0, 0.0, 1.0]),
      "strat3": np.concatenate([np.zeros(G), np.ones(G)])}


def fit(y, pred, mask, kind, mbar, grp, objective):
    med = np.median(pred, axis=0)
    score = (crps_ensemble if objective == "crps" else threshold_weighted_crps)

    def obj(p):
        adj = apply_corr(pred, med, kind, p, mbar, grp)
        return float(score(y[mask], adj[:, mask]).mean())

    r = minimize(obj, X0[kind], method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 4000,
                          "maxfev": 4000})
    return r.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["npe_student", "npe_contam"])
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

    def pick(n):
        for pre, s, d in reg:
            if n.startswith(pre):
                return s, d
        raise KeyError(n)

    rows = []

    def record(label, pt, pp):
        r = {"model": label}
        for tag, y, p, te in [("ev", y_ev, pt, te_ev), ("poly", y_pl, pp, te_pl)]:
            r.update({f"{tag}_{k}": v for k, v in metrics(y, p, te).items()})
        rows.append(r)
        print(f"  {label:<34} ev CRPS {r['ev_crps']:.4f} twC {r['ev_twcrps']:.4f} "
              f"rb {r['ev_resid_big']:+.2f} | poly CRPS {r['poly_crps']:.4f} "
              f"twC {r['poly_twcrps']:.4f} rb {r['poly_resid_big']:+.2f} "
              f"cov {r['poly_cov90']:.3f}", flush=True)

    for name in args.models:
        f = OUTPUT_DIR / f"phase2_{name}_posterior.parquet"
        if not f.exists():
            print(f"! missing {f}")
            continue
        th = torch.tensor(np.array(pd.read_parquet(f)["tensor"].tolist(),
                                   dtype=np.float32))
        sim, dim = pick(name)
        torch.manual_seed(args.seed)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        pt, pp = o["total"].cpu().numpy(), o["poly"].cpu().numpy()
        print(f"\n=== {name} ===", flush=True)
        record(name, pt, pp)

        med_ev, med_pl = np.median(pt, axis=0), np.median(pp, axis=0)
        mb_ev, mb_pl = float(med_ev[tr_ev].mean()), float(med_pl[tr_pl].mean())
        g_ev, g_pl = groups(med_ev, tr_ev), groups(med_pl, tr_pl)
        for objective in ["crps", "twcrps"]:
            for kind in ["scale", "affine+scale", "strat3"]:
                p_ev = fit(y_ev, pt, tr_ev, kind, mb_ev, g_ev, objective)
                p_pl = fit(y_pl, pp, tr_pl, kind, mb_pl, g_pl, objective)
                record(f"{name} +{kind} [{objective}]",
                       apply_corr(pt, med_ev, kind, p_ev, mb_ev, g_ev),
                       apply_corr(pp, med_pl, kind, p_pl, mb_pl, g_pl))
                if kind == "strat3":
                    print(f"      poly a={np.round(p_pl[:G],3)} "
                          f"c={np.round(p_pl[G:],3)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase11_recal2_metrics.csv", index=False)
    print("\n=== TEST summary ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUTPUT_DIR / 'phase11_recal2_metrics.csv'}")


if __name__ == "__main__":
    main()
