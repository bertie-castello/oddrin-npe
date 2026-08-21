"""Phase 13b -- are the model fix and the post-hoc fix additive?

`npe_zipoly_lam642` (zero-inflation built into the simulator, lam pinned at the
phase 12 optimum) gave the best event CRPS in the study, 0.2983, and moved tau
from 1.786 to 1.322 -- but left polygon CRPS at 0.0585, a tie with the
baseline, while the purely post-hoc `shrink + zi_size` reached 0.0520.

They repair different things, so this checks whether stacking them helps or
whether they are two routes to the same correction. The post-hoc layers are
applied to the zipoly model's own predictive, fitted on TRAIN polygons and
evaluated on TEST.

Events are deliberately left untouched: their coverage is 0.877, already under
nominal 0.90, so shrinking them would trade calibration for CRPS.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import crps_ensemble, randomized_pit
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.simulator import MortalitySimulator
from npe_oddrin.zipoly import ZeroInflatedPolySimulator
from phase12_zeroinflate import (apply_channel, fit_channel, fit_scale,
                                 from_counts, full_metrics, to_counts)


def main():
    events = load_events_cached()
    lt, lp, _, _, tre, trp = observed_vectors(events)
    y_ev, y_pl = lt.numpy(), lp.numpy()
    tr_pl, te_pl = trp.numpy(), ~trp.numpy()
    te_ev = ~tre.numpy()

    sim = ZeroInflatedPolySimulator(
        events, base=MortalitySimulator(events, device="cuda"),
        n_base=12, lam_fixed=6.42)
    th = torch.tensor(np.array(pd.read_parquet(
        OUTPUT_DIR / "phase2_npe_zipoly_lam642_posterior.parquet"
    )["tensor"].tolist(), dtype=np.float32))
    torch.manual_seed(11)
    pr = sim.simulate(th[:2000, :13], subset="All")
    pt, pp = pr["total"].numpy(), pr["poly"].numpy()

    rng = np.random.default_rng(99)
    U = rng.random(pp.shape)
    c = fit_scale(y_pl, pp, tr_pl)
    med = np.median(pp, axis=0)
    pps = med[None, :] + c * (pp - med[None, :])
    print(f"fitted poly shrink c = {c:.3f}\n")

    hdr = (f"{'variant':<26}{'polyCRPS':>10}{'cov90':>8}"
           f"{'zeroBrier':>11}{'calibErr':>10}{'nonzero':>9}")
    print(hdr)
    print("-" * len(hdr))
    n_obs = int((to_counts(y_pl[te_pl]) >= 0.5).sum())
    print(f"{'observed':<26}{'':>10}{'':>8}{'':>11}{'':>10}{n_obs:>9}")

    def show(lab, P):
        m = full_metrics(y_pl, P, te_pl)
        print(f"{lab:<26}{m['crps']:>10.4f}{m['cov90']:>8.3f}"
              f"{m['zero_brier']:>11.4f}{m['zero_calib_err']:>10.4f}"
              f"{m['nonzero_pred']:>9.1f}")

    show("zipoly_lam642 (raw)", pp)
    show("  +shrink", pps)
    for lab, P in [("  +zi_size", pp), ("  +shrink+zi_size", pps)]:
        par = fit_channel(y_pl, P, tr_pl, "zi_size", U)
        show(lab, from_counts(apply_channel(to_counts(P), "zi_size", par, U)))
        print(f"      (pi={1/(1+np.exp(-par[0])):.3f}, lam={np.exp(par[1]):.2f})")

    q = randomized_pit(y_ev[te_ev], pt[:, te_ev])
    print(f"\nevents untouched: ev CRPS "
          f"{crps_ensemble(y_ev[te_ev], pt[:, te_ev]).mean():.4f}  "
          f"cov90 {((q >= 0.05) & (q <= 0.95)).mean():.3f}")


if __name__ == "__main__":
    main()


def write_comparison_row():
    """Append the combined model+post-hoc row using phase5_compare.py columns."""
    import numpy as np, pandas as pd, torch
    from _common import crps_ensemble, randomized_pit
    from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
    from npe_oddrin.data import load_events_cached, observed_vectors
    from npe_oddrin.simulator import MortalitySimulator
    from npe_oddrin.zipoly import ZeroInflatedPolySimulator
    BIG = np.log(100 + LOG_OFFSET)
    events = load_events_cached()
    lt, lp, _, _, tre, trp = observed_vectors(events)
    y_ev, y_pl = lt.numpy(), lp.numpy()
    tr_pl, te_pl, te_ev = trp.numpy(), ~trp.numpy(), ~tre.numpy()

    def M(y, p, m):
        yv, q = y[m], p[:, m]
        med = np.median(q, 0); r = randomized_pit(yv, q); big = yv > BIG
        o = {"crps": float(crps_ensemble(yv, q).mean()),
             "cov50": float(((r >= .25) & (r <= .75)).mean()),
             "cov90": float(((r >= .05) & (r <= .95)).mean()),
             "cov95": float(((r >= .025) & (r <= .975)).mean()),
             "resid_mean": float((yv - med).mean())}
        if big.any():
            o["resid_big"] = float((yv - med)[big].mean())
            o["frac_above_big"] = float(((yv - med) > 0)[big].mean())
        return o

    sim = ZeroInflatedPolySimulator(
        events, base=MortalitySimulator(events, device="cuda"),
        n_base=12, lam_fixed=6.42)
    th = torch.tensor(np.array(pd.read_parquet(
        OUTPUT_DIR / "phase2_npe_zipoly_lam642_posterior.parquet"
    )["tensor"].tolist(), dtype=np.float32))
    torch.manual_seed(11)
    pr = sim.simulate(th[:2000, :13], subset="All")
    pt, pp = pr["total"].numpy(), pr["poly"].numpy()
    U = np.random.default_rng(99).random(pp.shape)
    par = fit_channel(y_pl, pp, tr_pl, "zi_size", U)
    adj = from_counts(apply_channel(to_counts(pp), "zi_size", par, U))
    row = dict(model="npe_zipoly_lam642_zi", family="zero-inflated + post-hoc",
               n_params=13, budget=61440,
               **{f"ev_{k}": v for k, v in M(y_ev, pt, te_ev).items()},
               **{f"poly_{k}": v for k, v in M(y_pl, adj, te_pl).items()},
               budget_frac_of_abc=61440 / 2_500_000)
    f = OUTPUT_DIR / "phase5_comparison.csv"
    old = pd.read_csv(f)
    out = pd.concat([old[old.model != row["model"]], pd.DataFrame([row])],
                    ignore_index=True).sort_values("poly_crps")
    out.to_csv(f, index=False)
    cols = ["model", "ev_crps", "ev_cov90", "poly_crps", "poly_cov90"]
    print("\n" + out[cols].head(8).to_string(index=False,
          float_format=lambda v: f"{v:.4f}"))
