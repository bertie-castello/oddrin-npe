"""Phase 11e -- proper measures of large-value bias, and the shrink rows for
the phase 5 comparison table.

Two jobs.

(1) `resid_big` cannot settle the bias question. It averages `y - median` over
    the dims where the REALISED y was large, and its null for a calibrated
    forecast is +2.5 (poly), not 0. But "the null isn't zero" does not mean
    "there is no bias" -- it means that statistic cannot see it. The scatter
    plots do show the largest observed values sitting above their predictions,
    and that needs a measure which is not defined by conditioning on the
    outcome. Four are computed here:

    exceedance   For thresholds u, the observed number of dims with y > u,
                 against the predictive's own distribution of that count.
                 If the model cannot produce enough large values, the observed
                 count sits in the upper tail of its null. No outcome
                 selection: the threshold is fixed in advance, and the
                 comparison is count-vs-count.
    pit_decile   Randomized PIT uniformity within deciles of the PREDICTED
                 median. Localises miscalibration by forecast regime.
    zero_rel     Reliability of the predicted P(y = 0): bin dims by that
                 probability, compare with the observed zero frequency. This is
                 the "zeros predicted non-zero and vice versa" complaint.
    discrim      Spearman rank correlation between predicted median and
                 observation, and AUC for the event y > 100 deaths. Separates
                 "cannot rank which will be large" from "ranks them but is
                 systematically low".

    The distinction that matters: calibration says the predictive is right on
    average given the forecast; discrimination says the forecast can tell large
    from small at all. A model can be perfectly calibrated and still useless at
    picking which event will be catastrophic, and the scatter plot would look
    exactly as described.

(2) Appends the variance-shrink variants to outputs/phase5_comparison.csv using
    the same columns and metric definitions as scripts/phase5_compare.py, so
    they sit alongside every other model. The shrink is fitted on TRAIN and
    applied to TEST; poly-only and both-axes rows are added separately, because
    events already UNDER-cover (0.86 < 0.90) and shrinking them makes coverage
    worse even though it improves CRPS.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import crps_ensemble, randomized_pit
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.robust_sim import ContaminatedSimulator, StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

BIG = np.log(100 + LOG_OFFSET)
ABC_BUDGET = 2_500_000


def eval_predictive(y, pred, mask):
    """Identical definition to scripts/phase5_compare.py."""
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > BIG
    out = {"crps": float(crps_ensemble(yv, p).mean()),
           "cov50": float(((q >= 0.25) & (q <= 0.75)).mean()),
           "cov90": float(((q >= 0.05) & (q <= 0.95)).mean()),
           "cov95": float(((q >= 0.025) & (q <= 0.975)).mean()),
           "resid_mean": float((yv - med).mean())}
    if big.any():
        out["resid_big"] = float((yv - med)[big].mean())
        out["frac_above_big"] = float(((yv - med) > 0)[big].mean())
    return out


# --------------------------------------------------------------------------
# proper large-value diagnostics
# --------------------------------------------------------------------------
def to_counts(v):
    """log(y+10) -> integer counts. Comparisons must happen here: the simulator
    writes log in float32 and numpy's log(10) is float64, so a threshold test
    on the log scale silently misclassifies every exact zero."""
    return np.rint(np.exp(v) - LOG_OFFSET).clip(min=0)


def exceedance(y, pred, counts=(1, 10, 100, 1000)):
    """Observed vs predictive-null number of dims reaching each count."""
    rows = []
    yc, pc = to_counts(y), to_counts(pred)
    for c in counts:
        obs = int((yc >= c).sum())
        per_draw = (pc >= c).sum(axis=1)           # (S,) null distribution
        q = float((per_draw < obs).mean())
        rows.append(dict(threshold=c, observed=obs,
                         expected=float(per_draw.mean()),
                         null_lo=float(np.quantile(per_draw, 0.05)),
                         null_hi=float(np.quantile(per_draw, 0.95)),
                         quantile=q))
    return pd.DataFrame(rows)


def pit_decile(y, pred, n_bin=4):
    """PIT by predicted-median stratum. A median of exactly zero is its own
    stratum: most polygons sit there, so quantile edges would otherwise all
    collapse onto it and every dim would land in one bin."""
    med = to_counts(np.median(pred, axis=0))
    q = randomized_pit(y, pred)
    zero = med < 0.5
    masks = [("median 0", zero)]
    rest = med[~zero]
    if rest.size >= 4 * n_bin:
        edges = np.quantile(rest, np.linspace(0, 1, n_bin + 1))
        edges[-1] += 1e-9
        for b in range(n_bin):
            masks.append((f"{edges[b]:.0f}-{edges[b+1]:.0f}",
                          (~zero) & (med >= edges[b]) & (med < edges[b + 1])))
    else:
        masks.append(("median >0", ~zero))
    rows = []
    for lab, m in masks:
        if m.sum() < 3:
            continue
        rows.append(dict(stratum=lab, n=int(m.sum()),
                         pit_mean=float(q[m].mean()),
                         frac_above_med=float((q[m] > 0.5).mean()),
                         obs_mean_count=float(to_counts(y)[m].mean()),
                         pred_mean_count=float(med[m].mean())))
    return pd.DataFrame(rows)


def zero_reliability(y, pred, n_bin=5):
    """Predicted P(y = 0) vs realised zero frequency."""
    p0 = (to_counts(pred) < 0.5).mean(axis=0)
    obs0 = (to_counts(y) < 0.5).astype(float)
    rows = []
    edges = np.linspace(0, 1, n_bin + 1)
    for b in range(n_bin):
        m = (p0 >= edges[b]) & (p0 < edges[b + 1] + (1e-9 if b == n_bin - 1 else 0))
        if m.sum() < 3:
            continue
        rows.append(dict(pred_p0_lo=edges[b], pred_p0_hi=edges[b + 1],
                         n=int(m.sum()), mean_pred_p0=float(p0[m].mean()),
                         observed_zero_frac=float(obs0[m].mean())))
    return pd.DataFrame(rows)


def discrimination(y, pred):
    med = np.median(pred, axis=0)
    rho = float(spearmanr(med, y).statistic)
    lab = (to_counts(y) >= 100).astype(int)
    prob = (to_counts(pred) >= 100).mean(axis=0)
    if lab.sum() == 0 or lab.sum() == len(lab):
        return dict(spearman=rho, auc=np.nan, n_pos=int(lab.sum()))
    pos, neg = prob[lab == 1], prob[lab == 0]
    auc = float((pos[:, None] > neg[None, :]).mean()
                + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return dict(spearman=rho, auc=auc, n_pos=int(lab.sum()))


def fit_scale(y, pred, mask):
    med = np.median(pred, axis=0)

    def obj(p):
        adj = med[None, :] + p[0] * (pred - med[None, :])
        return float(crps_ensemble(y[mask], adj[:, mask]).mean())
    r = minimize(obj, np.array([1.0]), method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 500})
    return float(r.x[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["npe_contam", "npe_student"])
    ap.add_argument("--n-pred", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--write-comparison", action="store_true")
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    tr_ev, te_ev = train_ev.numpy(), ~train_ev.numpy()
    tr_pl, te_pl = train_poly.numpy(), ~train_poly.numpy()

    base = MortalitySimulator(events, device=args.device)
    stt = StudentTSimulator(events, device=args.device)
    new_rows = []

    for name in args.models:
        if name.startswith("npe_student"):
            sim, dim, budget = stt, 13, 61440
        elif name.startswith("npe_contam"):
            sim, dim, budget = ContaminatedSimulator(events, base=base, n_base=12), 14, 61440
        else:
            sim, dim, budget = base, 12, 61440
        th = torch.tensor(np.array(pd.read_parquet(
            OUTPUT_DIR / f"phase2_{name}_posterior.parquet")["tensor"].tolist(),
            dtype=np.float32))
        torch.manual_seed(args.seed)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        pt, pp = o["total"].cpu().numpy(), o["poly"].cpu().numpy()

        c_ev = fit_scale(y_ev, pt, tr_ev)
        c_pl = fit_scale(y_pl, pp, tr_pl)
        m_ev, m_pl = np.median(pt, axis=0), np.median(pp, axis=0)
        pt_s = m_ev[None, :] + c_ev * (pt - m_ev[None, :])
        pp_s = m_pl[None, :] + c_pl * (pp - m_pl[None, :])

        for lab, P_ev, P_pl in [(name, pt, pp),
                                (f"{name}_shrinkpoly", pt, pp_s),
                                (f"{name}_shrinkboth", pt_s, pp_s)]:
            r_ev = eval_predictive(y_ev, P_ev, te_ev)
            r_pl = eval_predictive(y_pl, P_pl, te_pl)
            row = {"model": lab, "family": "post-hoc shrink" if "shrink" in lab
                   else "error-model NPE", "n_params": dim, "budget": budget,
                   **{f"ev_{k}": v for k, v in r_ev.items()},
                   **{f"poly_{k}": v for k, v in r_pl.items()},
                   "budget_frac_of_abc": budget / ABC_BUDGET}
            new_rows.append(row)
            print(f"{lab:<26} ev CRPS {r_ev['crps']:.4f} cov90 {r_ev['cov90']:.3f}"
                  f" | poly CRPS {r_pl['crps']:.4f} cov90 {r_pl['cov90']:.3f}",
                  flush=True)
        print(f"   fitted shrink: ev {c_ev:.3f}, poly {c_pl:.3f}\n", flush=True)

        # ---- proper large-value diagnostics on the UNCORRECTED predictive ---
        print(f"--- {name}: large-value diagnostics (test) ---")
        for tag, y, p, m in [("event", y_ev, pt, te_ev), ("poly", y_pl, pp, te_pl)]:
            yv, pv = y[m], p[:, m]
            print(f"  [{tag}] exceedance counts (observed vs predictive null)")
            print(exceedance(yv, pv).to_string(index=False,
                  float_format=lambda v: f"{v:.2f}"))
            print(f"  [{tag}] PIT by quintile of predicted median")
            print(pit_decile(yv, pv).to_string(index=False,
                  float_format=lambda v: f"{v:.3f}"))
            d = discrimination(yv, pv)
            print(f"  [{tag}] discrimination: Spearman {d['spearman']:.3f}, "
                  f"AUC(y>100) {d['auc']:.3f} on {d['n_pos']} positives")
            if tag == "poly":
                print(f"  [{tag}] zero reliability")
                print(zero_reliability(yv, pv).to_string(index=False,
                      float_format=lambda v: f"{v:.3f}"))
        print()

    df_new = pd.DataFrame(new_rows)
    df_new.to_csv(OUTPUT_DIR / "phase11_shrink_rows.csv", index=False)
    if args.write_comparison:
        f = OUTPUT_DIR / "phase5_comparison.csv"
        old = pd.read_csv(f)
        keep = old[~old.model.isin(df_new.model)]
        out = pd.concat([keep, df_new], ignore_index=True)
        out = out.sort_values("poly_crps")
        out.to_csv(f, index=False)
        print(f"appended {len(df_new)} rows to {f}")
        cols = ["model", "ev_crps", "ev_cov90", "poly_crps", "poly_cov90",
                "poly_resid_big"]
        print(out[cols].head(14).to_string(index=False,
              float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
