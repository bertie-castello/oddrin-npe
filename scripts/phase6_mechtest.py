"""Historical mechanism test for raising `top_share` without inflating spread.

This was motivated by a stale pooled-screen artefact that appeared to place
`top_share` beyond the posterior-predictive 99th percentile.  The corrected
Phase-11 screen (current 23-statistic code, regenerated bank and posterior
predictive) gives q=0.876, so concentration is not a detected 1--99% failure.
The sweep remains useful as a documented negative/control experiment, but none
of its arms should be promoted from this statistic.  The one corrected screen
failure is instead `dead_event_share` (q=0.0046): the base model produces too
many zero-death events.

Four mechanisms are swept at fixed theta (drawn from the NPE posterior), so
this measures the direction each one moves the statistics, not a refit:

  mmi2    convex response to intensity   D += c * [ (I - 6)_+^2  - weighted mean ]
  dens2   convex response to density     D += c * [ PDens^2      - weighted mean ]
  skew    right-skewed local error       xi marginal = sinh(asinh(Z) + eps),
                                         restandardised to mean 0 / var 1
  nugget  variance-preserving nugget     Z -> sqrt(1-w) Z + sqrt(w) N(0,1)

Both convex terms are centred by their population-weighted mean over each
event's exposed cells, so they redistribute damage across cells without
shifting its average -- otherwise the arm would move `top_share` merely by
changing the overall level, which mu would absorb on a refit anyway.

`skew` keeps the GRF's Gaussian copula and reshapes only the marginal law.  Its
marginal variance is held at 1 by construction, but nonlinear transformation
does change Pearson covariance/range; a production model must therefore report
the transformed correlation curve (and, if needed, retune the latent range).
This is the sinh-arcsinh family (Jones & Pewsey): a monotone reshaping with a
pure skewness knob, which is what "skew-normal or log-gamma xi" needs and is
closed-form on a GPU, unlike a gamma quantile transform over millions of cells.

`nugget` REALLOCATES variance rather than adding it (total stays tau*sigma), so
it is a fair test of "is the spatial structure wrong" rather than a disguised
scale increase.

Every arm reduces to the baseline exactly at coefficient 0, which is asserted.

    python scripts/phase6_mechtest.py --n-sims 2048 --device cuda
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.simulator import MortalitySimulator
from phase6_sumscreen import (build_design, compute_stats, event_features,
                              polygon_features, variogram_pairs)

torch.set_grad_enabled(False)

MMI_PIVOT = 6.0
# statistics the test is judged on: the target, then the two that must NOT move
WATCH = ["top_share", "within_sd", "vario_short", "vario_mid",
         "poly_level", "event_level", "zero_share"]


def _centred(t, pop):
    """Population-weighted centring of a cell-level term, inf-safe.

    Standardised PDens is +-inf in 14,490 cells across 40 events -- exactly the
    cells with zero WorldPop population, so they contribute no deaths and the
    baseline simulator is unaffected. But their weight is 0, and 0 * inf = NaN,
    which would poison the weighted mean. Non-finite cells are dropped from the
    mean and given a zero term.
    """
    ok = torch.isfinite(t)
    w = torch.where(ok, pop, torch.zeros_like(pop))
    w = w / w.sum().clamp_min(1e-9)
    m = (torch.where(ok, t, torch.zeros_like(t)) * w).sum()
    return torch.where(ok, t - m, torch.zeros_like(t))


class ConvexMMI(MortalitySimulator):
    """D += c * centred (I - pivot)_+^2 -- convex in shaking intensity."""

    def set_coef(self, c):
        self.c = float(c)

    def _extra_vuln_cell(self, i, theta, h, mmi_f):
        if self.c == 0.0:
            return 0.0
        prep = self._prep[i]
        t = (mmi_f - MMI_PIVOT).clamp_min(0.0) ** 2
        return self.c * _centred(t, prep["pop_rounded"].reshape(-1))[None, :]


class ConvexDens(MortalitySimulator):
    """D += c * centred PDens^2 -- convex in (standardised) population density."""

    def set_coef(self, c):
        self.c = float(c)

    def _extra_vuln_cell(self, i, theta, h, mmi_f):
        if self.c == 0.0:
            return 0.0
        prep = self._prep[i]
        t = prep["covs"][:, 0] ** 2
        return self.c * _centred(t, prep["pop_rounded"].reshape(-1))[None, :]


class SkewXi(MortalitySimulator):
    """Right-skewed local error: monotone marginal reshaping of the same GRF."""

    _moments: dict = {}

    def set_coef(self, eps):
        self.eps = float(eps)

    @classmethod
    def moments(cls, eps, n=1 << 21):
        """Mean/sd of sinh(asinh(Z) + eps), Z ~ N(0,1). Cached per eps."""
        key = round(eps, 6)
        if key not in cls._moments:
            g = torch.Generator().manual_seed(0)
            z = torch.randn(n, generator=g, dtype=torch.float64)
            x = torch.sinh(torch.asinh(z) + eps)
            cls._moments[key] = (float(x.mean()), float(x.std()))
        return cls._moments[key]

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        eps_event = torch.randn(B, 1, dtype=self.dtype,
                                device=self.device) * sigma[:, None]
        Z = self._grf_for(i).draw(B)
        if self.eps != 0.0:
            m, s = self.moments(self.eps)
            Z = (torch.sinh(torch.asinh(Z) + self.eps) - m) / s
        return eps_event, (tau * sigma)[:, None] * Z


class NuggetXi(MortalitySimulator):
    """Variance-preserving nugget: fraction w of the local variance made iid."""

    def set_coef(self, w):
        self.w = float(w)

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        eps_event = torch.randn(B, 1, dtype=self.dtype,
                                device=self.device) * sigma[:, None]
        Z = self._grf_for(i).draw(B)
        if self.w > 0.0:
            N = torch.randn_like(Z)
            Z = (1 - self.w) ** 0.5 * Z + self.w ** 0.5 * N
        return eps_event, (tau * sigma)[:, None] * Z


ARMS = {
    "mmi2":   (ConvexMMI,  [0.0, 0.02, 0.05, 0.10, 0.20]),
    "dens2":  (ConvexDens, [0.0, 0.05, 0.10, 0.20, 0.40]),
    # Both signs are required.  Positive epsilon creates a right tail but,
    # after mean/variance standardisation, also moves the marginal median
    # down; the median pooled-concentration statistic can therefore move in
    # the opposite direction from the far-tail probability.
    "skew":   (SkewXi,     [-0.70, -0.40, -0.20, 0.0, 0.20, 0.40, 0.70]),
    "nugget": (NuggetXi,   [0.0, 0.10, 0.25, 0.50]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior",
                    default="outputs/phase2_npe_subnat_posterior.parquet")
    ap.add_argument("--n-sims", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--out", default="outputs/phase6_mechtest")
    args = ap.parse_args()

    t0 = time.time()
    events = load_events_cached()
    log_total_o, log_poly_o, *_ = observed_vectors(events)

    pf = polygon_features(events)
    ev_idx, ev_off = event_features(events)
    remap = torch.full((len(events),), -1, dtype=torch.long)
    remap[ev_idx] = torch.arange(len(ev_idx))
    pf["event_local"] = remap[pf["event"]]
    cnt = torch.bincount(pf["event_local"], minlength=len(ev_idx))
    pf["multi_mask"] = (cnt >= 2)[pf["event_local"]]
    vp = variogram_pairs(pf)
    design = build_design(pf)

    d = pd.read_parquet(args.posterior)
    th_post = torch.tensor(np.stack(d[d.columns[0]].to_numpy()),
                           dtype=torch.float32)
    g = torch.Generator().manual_seed(args.seed)
    theta = th_post[torch.randint(len(th_post), (args.n_sims,), generator=g)]

    obs = compute_stats(log_poly_o[pf["col"]].to(torch.float64)[None, :],
                        log_total_o[ev_idx].to(torch.float64)[None, :],
                        pf, ev_idx, ev_off, vp, design)

    def run(sim, coef):
        sim.set_coef(coef)
        lps, lts = [], []
        for b in range(0, args.n_sims, args.batch):
            o = sim.simulate(theta[b: b + args.batch].to(args.device),
                             subset="All", seed=args.seed + b)
            lps.append(o["poly"][:, pf["col"]].cpu())
            lts.append(o["total"][:, ev_idx].cpu())
        return compute_stats(torch.cat(lps).to(torch.float64),
                             torch.cat(lts).to(torch.float64),
                             pf, ev_idx, ev_off, vp, design)

    rows, base_ref = [], None
    for arm in args.arms:
        cls, coefs = ARMS[arm]
        sim = cls(events, device=args.device)
        print(f"\n=== {arm} ===", flush=True)
        print(f"{'coef':>7}" + "".join(f"{w:>14}" for w in WATCH), flush=True)
        print(f"{'OBSERVED':>7}" + "".join(
            f"{float(obs[w]):>14.3f}" for w in WATCH), flush=True)
        for c in coefs:
            S = run(sim, c)
            med = {w: float(S[w].median()) for w in WATCH}
            q = {w: float((S[w] < float(obs[w])).to(torch.float64).mean())
                 for w in WATCH}
            if c == 0.0:
                # every arm must reduce to the baseline simulator at coef 0
                if base_ref is None:
                    base_ref = med
                else:
                    for w in WATCH:
                        assert abs(med[w] - base_ref[w]) < 1e-9, (
                            f"{arm} at coef 0 differs from baseline in {w}: "
                            f"{med[w]} vs {base_ref[w]}")
            print(f"{c:>7.2f}" + "".join(f"{med[w]:>14.3f}" for w in WATCH),
                  flush=True)
            rows.append(dict(arm=arm, coef=c, median=med, q_obs=q))
        print(f"{'q_obs@max':>7}" + "".join(
            f"{rows[-1]['q_obs'][w]:>14.3f}" for w in WATCH), flush=True)

    with open(args.out + ".json", "w") as f:
        json.dump(dict(observed={w: float(obs[w]) for w in WATCH},
                       n_sims=args.n_sims, rows=rows), f, indent=1)
    print(f"\nwrote {args.out}.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
