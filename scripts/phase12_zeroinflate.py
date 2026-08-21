"""Phase 12 -- reporting models that produce more zeros, and what they cost.

Diagnosis being addressed (phase 11e, npe_contam, test polygons): the predicted
probability of zero is systematically too low wherever it is not already near 1.

    model says P(zero)   0.2-0.4   0.4-0.6   0.6-0.8
    observed zero frac      0.48      0.71      0.92

In aggregate the model puts deaths in ~104 polygons where 62 are observed.

Four reporting channels are tested, each applied to the predictive counts and
each fitted on TRAIN dimensions then applied unchanged to TEST:

  zi_const     y -> 0 with constant probability pi                    1 param
  zi_size      y -> 0 with probability pi / (1 + y/lam): suppression
               concentrated on small counts                           2 params
  thresh       y -> 0 if y < T (hard reporting threshold)             1 param
  thresh_soft  y -> 0 with probability 1 / (1 + (y/T)^k): a smooth
               under-reporting curve -- a polygon with 2 deaths often
               goes unrecorded, one with 500 never does                2 params

`thresh_soft` is the one the diagnosis actually implies: the miscalibration is
concentrated where expected counts are small, not spread evenly, so a constant
zero-inflation would have to damage the large end to fix the small end.

Each is also tested on top of the phase 11 variance shrink, since that is the
other correction currently in the table.

Two implementation points that matter:

  * the uniforms driving the zeroing are drawn ONCE and reused for every
    parameter value, so the objective is a deterministic function of the
    parameters. Redrawing inside the optimiser makes the objective noisy and
    Nelder-Mead wanders.
  * everything happens in count space. The simulator writes log(y+10) in
    float32 while numpy's log(10) is float64, so a zero test on the log scale
    misclassifies every exact zero (this bit an earlier version of the phase 11
    diagnostics).

Reported alongside CRPS: the Brier score for the event {y = 0}, which is proper
and is the direct measure of the defect, plus the predicted vs observed count
of non-zero dimensions.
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


def to_counts(v):
    return np.rint(np.exp(v) - LOG_OFFSET).clip(min=0)


def from_counts(c):
    return np.log(c + LOG_OFFSET)


# --------------------------------------------------------------------------
# reporting channels: p_zero(y) in [0, 1]
# --------------------------------------------------------------------------
def p_zero(kind, yc, p):
    if kind == "zi_const":
        return np.full_like(yc, 1 / (1 + np.exp(-p[0])))
    if kind == "zi_size":
        pi = 1 / (1 + np.exp(-p[0]))
        lam = np.exp(p[1])
        return pi / (1 + yc / lam)
    if kind == "thresh":
        return (yc < np.exp(p[0])).astype(yc.dtype)
    if kind == "thresh_soft":
        T, k = np.exp(p[0]), np.exp(p[1])
        with np.errstate(divide="ignore", over="ignore"):
            return 1.0 / (1.0 + (np.maximum(yc, 1e-9) / T) ** k)
    raise KeyError(kind)


X0 = {"zi_const": np.array([-2.0]), "zi_size": np.array([-1.0, 0.7]),
      "thresh": np.array([0.7]), "thresh_soft": np.array([0.7, 0.7])}


def apply_channel(yc, kind, p, U):
    return np.where(U < p_zero(kind, yc, p), 0.0, yc)


# --------------------------------------------------------------------------
def zero_metrics(y, pred):
    """Brier score for {y = 0} plus predicted/observed non-zero counts."""
    yc, pc = to_counts(y), to_counts(pred)
    p0 = (pc < 0.5).mean(axis=0)
    obs0 = (yc < 0.5).astype(float)
    brier = float(((p0 - obs0) ** 2).mean())
    # reliability: mean |predicted - observed| over quintiles of p0
    err, tot = 0.0, 0
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        m = (p0 >= lo) & (p0 < hi)
        if m.sum() >= 3:
            err += m.sum() * abs(p0[m].mean() - obs0[m].mean())
            tot += m.sum()
    return {"zero_brier": brier,
            "zero_calib_err": float(err / max(tot, 1)),
            "nonzero_pred": float((pc >= 0.5).sum(axis=1).mean()),
            "nonzero_obs": int((yc >= 0.5).sum())}


def comparison_metrics(y, pred, mask):
    """Exactly the columns scripts/phase5_compare.py writes."""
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


def full_metrics(y, pred, mask):
    yv, p = y[mask], pred[:, mask]
    q = randomized_pit(yv, p)
    m = {"crps": float(crps_ensemble(yv, p).mean()),
         "twcrps": float(threshold_weighted_crps(yv, p).mean()),
         "cov90": float(((q >= 0.05) & (q <= 0.95)).mean())}
    m.update(zero_metrics(yv, p))
    return m


def fit_scale(y, pred, mask):
    med = np.median(pred, axis=0)

    def obj(p):
        return float(crps_ensemble(
            y[mask], (med[None, :] + p[0] * (pred - med[None, :]))[:, mask]).mean())
    return float(minimize(obj, np.array([1.0]), method="Nelder-Mead",
                          options={"xatol": 1e-5, "fatol": 1e-10}).x[0])


def fit_channel(y, pred, mask, kind, U):
    yc = to_counts(pred)

    def obj(p):
        adj = from_counts(apply_channel(yc, kind, p, U))
        return float(crps_ensemble(y[mask], adj[:, mask]).mean())
    r = minimize(obj, X0[kind], method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 2000})
    return r.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["npe_contam", "npe_subnat"])
    ap.add_argument("--n-pred", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--write-comparison", action="store_true")
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_ev, y_pl = log_total.numpy(), log_poly.numpy()
    tr_pl, te_pl = train_poly.numpy(), ~train_poly.numpy()
    tr_ev, te_ev = train_ev.numpy(), ~train_ev.numpy()

    base = MortalitySimulator(events, device=args.device)
    stt = StudentTSimulator(events, device=args.device)
    rows, comp_rows = [], []

    for name in args.models:
        f = OUTPUT_DIR / f"phase2_{name}_posterior.parquet"
        if not f.exists():
            print(f"! no posterior for {name}, skipping")
            continue
        if name.startswith("npe_student"):
            sim, dim = stt, 13
        elif name.startswith("npe_contam"):
            sim, dim = ContaminatedSimulator(events, base=base, n_base=12), 14
        else:
            sim, dim = base, 12
        th = torch.tensor(np.array(pd.read_parquet(f)["tensor"].tolist(),
                                   dtype=np.float32))
        torch.manual_seed(args.seed)
        o = sim.simulate(th[: args.n_pred, :dim].to(args.device), subset="All")
        pp = o["poly"].cpu().numpy()
        pt = o["total"].cpu().numpy()

        rng = np.random.default_rng(args.seed)
        U = rng.random(pp.shape)                    # drawn ONCE, reused
        c_pl = fit_scale(y_pl, pp, tr_pl)
        med = np.median(pp, axis=0)
        pp_s = med[None, :] + c_pl * (pp - med[None, :])
        U_s = U.copy()

        print(f"\n=== {name} (shrink c={c_pl:.3f}) ===", flush=True)
        hdr = (f"{'variant':<28}{'CRPS':>8}{'twCRPS':>9}{'cov90':>7}"
               f"{'zeroBrier':>11}{'calibErr':>10}{'nonzero':>9}")
        print(hdr); print("-" * len(hdr))
        print(f"{'observed nonzero polys':<28}{'':>8}{'':>9}{'':>7}{'':>11}"
              f"{'':>10}{int((to_counts(y_pl[te_pl]) >= 0.5).sum()):>9}")

        for base_lab, P, Uu in [("", pp, U), ("shrink+", pp_s, U_s)]:
            for kind in [None, "zi_const", "zi_size", "thresh", "thresh_soft"]:
                if kind is None:
                    adj, par = P, None
                else:
                    par = fit_channel(y_pl, P, tr_pl, kind, Uu)
                    adj = from_counts(apply_channel(to_counts(P), kind, par, Uu))
                m = full_metrics(y_pl, adj, te_pl)
                lab = f"{base_lab}{kind or 'raw'}"
                rows.append(dict(model=name, variant=lab, **m))
                print(f"{lab:<28}{m['crps']:>8.4f}{m['twcrps']:>9.4f}"
                      f"{m['cov90']:>7.3f}{m['zero_brier']:>11.4f}"
                      f"{m['zero_calib_err']:>10.4f}{m['nonzero_pred']:>9.1f}")
                if kind == "thresh_soft":
                    print(f"      fitted T={np.exp(par[0]):.2f} deaths, "
                          f"k={np.exp(par[1]):.2f}", flush=True)
                if lab == "shrink+zi_size":
                    comp_rows.append(dict(
                        model=f"{name}_shrink_zi", family="post-hoc reporting",
                        n_params=dim, budget=61440,
                        **{f"ev_{k}": v for k, v in
                           comparison_metrics(y_ev, pt, te_ev).items()},
                        **{f"poly_{k}": v for k, v in
                           comparison_metrics(y_pl, adj, te_pl).items()},
                        budget_frac_of_abc=61440 / 2_500_000))

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase12_zeroinflate.csv", index=False)

    if args.write_comparison and comp_rows:
        # Same columns and metric definitions as scripts/phase5_compare.py.
        # The zero channel is a POLYGON reporting model, so event predictives
        # are left untouched and only the poly_* columns change.
        f = OUTPUT_DIR / "phase5_comparison.csv"
        old = pd.read_csv(f)
        new = pd.DataFrame(comp_rows)
        out = pd.concat([old[~old.model.isin(new.model)], new], ignore_index=True)
        out.sort_values("poly_crps").to_csv(f, index=False)
        print(f"\nappended {len(new)} rows to {f}")
        cols = ["model", "ev_crps", "ev_cov90", "poly_crps", "poly_cov90"]
        print(out.sort_values("poly_crps")[cols].head(10).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUTPUT_DIR / 'phase12_zeroinflate.csv'}")


if __name__ == "__main__":
    main()
