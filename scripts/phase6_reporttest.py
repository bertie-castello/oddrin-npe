"""Mechanism test, part 3: a polygon-level REPORTING model.

Parts 1-2 showed that every cell-level latent mechanism (convex intensity,
convex density, skewed local error, nugget) either fails to move `top_share`
or moves it only by inflating within-event spread. At matched spread the best
was the nugget: 0.472 -> 0.609 against an observed 1.057.

The remaining hypothesis is that the concentration is not in the damage field
at all but in how deaths are ATTRIBUTED to reporting units: a share of an
event's deaths is recorded against the main affected polygon rather than the
one where they occurred. This acts downstream of the simulator, so it can raise
`top_share` without touching the cell-level field.

Two arms, both conserving the event total exactly (ODDRIN defines the total as
the polygon sum, so a reporting model that loses deaths would be inconsistent):

  attract     leakage to an A PRIORI attractor -- the event's most populous
              polygon, fixed from covariates and identical across simulations.
              y_k -> Binomial(y_k, 1-pi) for k != a; the removed deaths are
              added to y_a.

  attractmax  the same leakage but towards the REALISED argmax polygon. This is
              circular as a model -- it selects on the outcome -- and is
              included only as a CEILING: it bounds what any concentration
              mechanism of this form can achieve. Do not read it as a candidate.

Because the reporting model is a post-hoc transform of polygon counts, one set
of simulations per tau multiplier serves every pi, so all arms share identical
underlying draws and differ only in the transform.

As in part 2, arms are compared at MATCHED within_sd (interpolating over a tau
multiplier), since tau is free and would absorb any change in raw spread.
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

from npe_oddrin.config import LOG_OFFSET
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.simulator import MortalitySimulator
from phase6_mechtest_matched import TAU_MULT, interp_at
from phase6_sumscreen import (build_design, compute_stats, event_features,
                              polygon_features, variogram_pairs)

torch.set_grad_enabled(False)

PI = [0.0, 0.10, 0.25, 0.50, 0.75]
REPORT = ["top_share", "within_sd", "vario_short", "vario_mid", "zero_share",
          "poly_level"]


def attractor_index(pf, n_ev):
    """Per event, the index (into the polygon axis) of its most populous
    polygon. Fixed from covariates, so it does not select on the outcome."""
    loc = pf["event_local"]
    best = torch.full((n_ev,), -1, dtype=torch.long)
    bestpop = torch.full((n_ev,), -1.0, dtype=torch.float64)
    for k in range(len(loc)):
        e = int(loc[k])
        if float(pf["pop"][k]) > float(bestpop[e]):
            bestpop[e] = pf["pop"][k]
            best[e] = k
    return best


def apply_reporting(y, loc, n_ev, pi, attract, generator, use_max=False):
    """Move a fraction pi of each polygon's deaths to its event's attractor.

    y: (B, K) counts. Returns new counts with every event total preserved.
    """
    if pi <= 0.0:
        return y
    B, K = y.shape
    if use_max:
        big = torch.full((B, n_ev), -1.0, dtype=y.dtype)
        big.scatter_reduce_(1, loc[None, :].expand(B, -1), y,
                            reduce="amax", include_self=True)
        # first polygon attaining the event max, per (sim, event)
        is_max = (y == big[:, loc])
        rank = torch.arange(K, dtype=y.dtype)[None, :].expand(B, -1)
        pick = torch.full((B, n_ev), float(K), dtype=y.dtype)
        pick.scatter_reduce_(1, loc[None, :].expand(B, -1),
                             torch.where(is_max, rank, torch.full_like(rank, K)),
                             reduce="amin", include_self=True)
        target = pick[:, loc].to(torch.long)              # (B, K)
        is_target = target == torch.arange(K)[None, :]
    else:
        is_target = torch.zeros(B, K, dtype=torch.bool)
        valid = attract[attract >= 0]
        is_target[:, valid] = True

    keep = torch.distributions.Binomial(
        total_count=torch.where(is_target, torch.zeros_like(y), y),
        probs=torch.tensor(1.0 - pi, dtype=y.dtype)).sample()
    moved = torch.where(is_target, torch.zeros_like(y), y) - keep
    gained = torch.zeros(B, n_ev, dtype=y.dtype).index_add_(1, loc, moved)
    out = torch.where(is_target, y + gained[:, loc], keep)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior",
                    default="outputs/phase2_npe_subnat_posterior.parquet")
    ap.add_argument("--n-sims", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="outputs/phase6_reporttest")
    args = ap.parse_args()

    t0 = time.time()
    events = load_events_cached()
    log_total_o, log_poly_o, *_ = observed_vectors(events)

    pf = polygon_features(events)
    ev_idx, ev_off = event_features(events)
    remap = torch.full((len(events),), -1, dtype=torch.long)
    remap[ev_idx] = torch.arange(len(ev_idx))
    pf["event_local"] = remap[pf["event"]]
    n_ev = len(ev_idx)
    cnt = torch.bincount(pf["event_local"], minlength=n_ev)
    pf["multi_mask"] = (cnt >= 2)[pf["event_local"]]
    vp = variogram_pairs(pf)
    design = build_design(pf)
    loc = pf["event_local"]
    attract = attractor_index(pf, n_ev)

    obs = compute_stats(log_poly_o[pf["col"]].to(torch.float64)[None, :],
                        log_total_o[ev_idx].to(torch.float64)[None, :],
                        pf, ev_idx, ev_off, vp, design)
    tgt = {k: float(obs[k]) for k in REPORT}
    print("OBSERVED  " + "  ".join(f"{k}={tgt[k]:.3f}" for k in REPORT),
          flush=True)

    d = pd.read_parquet(args.posterior)
    th_post = torch.tensor(np.stack(d[d.columns[0]].to_numpy()),
                           dtype=torch.float32)
    g = torch.Generator().manual_seed(args.seed)
    theta0 = th_post[torch.randint(len(th_post), (args.n_sims,), generator=g)]

    sim = MortalitySimulator(events, device=args.device)
    sims = {}
    for f in TAU_MULT:
        th = theta0.clone()
        th[:, 1] = th[:, 1] * f
        lps, lts = [], []
        for b in range(0, args.n_sims, args.batch):
            o = sim.simulate(th[b: b + args.batch].to(args.device),
                             subset="All", seed=args.seed + b)
            lps.append(o["poly"][:, pf["col"]].cpu())
            lts.append(o["total"][:, ev_idx].cpu())
        lp = torch.cat(lps).to(torch.float64)
        sims[f] = ((lp.exp() - LOG_OFFSET).clamp_min(0.0).round(),
                   torch.cat(lts).to(torch.float64))
        print(f"  simulated tau x{f}  ({time.time()-t0:.0f}s)", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    rows, table = [], []
    for arm, use_max in [("attract", False), ("attractmax", True)]:
        for pi in PI:
            xs, ys, recs = [], [], []
            for f in TAU_MULT:
                y, lt = sims[f]
                y2 = apply_reporting(y, loc, n_ev, pi, attract, gen,
                                     use_max=use_max)
                if pi == 0.0:
                    assert torch.equal(y2, y), "pi=0 must be the identity"
                # event totals are conserved, so lt is unchanged by design
                tot_before = torch.zeros(y.shape[0], n_ev, dtype=y.dtype).index_add_(1, loc, y)
                tot_after = torch.zeros(y.shape[0], n_ev, dtype=y.dtype).index_add_(1, loc, y2)
                assert torch.allclose(tot_before, tot_after), "total not conserved"
                S = compute_stats(torch.log(y2 + LOG_OFFSET), lt,
                                  pf, ev_idx, ev_off, vp, design)
                m = {k: float(S[k].median()) for k in REPORT}
                xs.append(m["within_sd"]); ys.append(m["top_share"])
                recs.append(dict(f=f, **m))
            ts = interp_at(xs, ys, tgt["within_sd"])
            zs = interp_at(xs, [r["zero_share"] for r in recs], tgt["within_sd"])
            vs = interp_at(xs, [r["vario_short"] for r in recs], tgt["within_sd"])
            lab = "baseline" if pi == 0.0 else f"{arm} pi={pi}"
            rows.append(dict(arm=arm, pi=pi, matched_top_share=ts,
                             matched_zero_share=zs, sweep=recs))
            table.append((lab, ts, zs, vs))
            print(f"  {lab:<20} top_share@matched = "
                  f"{'n/a' if ts is None else f'{ts:.3f}'}", flush=True)

    print(f"\n{'arm':<20}{'top_share@m':>13}{'zero_share@m':>14}{'vario_short@m':>15}")
    print("-" * 62)
    print(f"{'OBSERVED':<20}{tgt['top_share']:>13.3f}{tgt['zero_share']:>14.3f}"
          f"{tgt['vario_short']:>15.3f}")
    seen = set()
    for lab, ts, zs, vs in sorted([r for r in table if r[1] is not None],
                                  key=lambda r: -r[1]):
        if lab == "baseline" and lab in seen:
            continue
        seen.add(lab)
        print(f"{lab:<20}{ts:>13.3f}{zs:>14.3f}{vs:>15.3f}")

    with open(args.out + ".json", "w") as f:
        json.dump(dict(observed=tgt, rows=rows), f, indent=1)
    print(f"\nwrote {args.out}.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
