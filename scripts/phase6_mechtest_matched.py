"""Mechanism test, part 2: `top_share` at MATCHED within-event spread.

Part 1 (phase6_mechtest.py) held theta fixed and asked whether an arm raises
`top_share` without raising `within_sd`. That criterion is too strict: tau is a
free parameter, so a refit would simply shrink the local error to absorb any
added dispersion. Judging an arm on raw within_sd therefore penalises it for
something the posterior would undo.

This script removes that confound. For each arm and coefficient it also sweeps
a multiplier f on tau, then reports `top_share` at the f where `within_sd`
equals the OBSERVED value (0.542), by linear interpolation in f. Every arm is
then compared at the same within-event spread, so the only question left is the
one that matters: at matched scale, which mechanism puts more of an event's
deaths into its worst polygon?

The baseline (coef 0) is swept too and is the reference: if an arm cannot beat
baseline `top_share` at matched within_sd, it changes scale rather than shape
and is not a candidate fix.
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
from phase6_mechtest import ARMS
from phase6_sumscreen import (build_design, compute_stats, event_features,
                              polygon_features, variogram_pairs)

torch.set_grad_enabled(False)

TAU_MULT = [0.4, 0.55, 0.7, 0.85, 1.0]
REPORT = ["top_share", "within_sd", "vario_short", "vario_mid", "zero_share"]


def interp_at(xs, ys, target):
    """Linear interpolation of y at the x where the paired series hits target.

    xs is the matched quantity (within_sd), ys the reported one (top_share);
    both are ordered by the tau multiplier. Returns None if target is not
    bracketed, so an arm that cannot reach the observed spread is reported as
    such rather than extrapolated.
    """
    for k in range(len(xs) - 1):
        a, b = xs[k], xs[k + 1]
        if (a - target) * (b - target) <= 0 and a != b:
            w = (target - a) / (b - a)
            return ys[k] + w * (ys[k + 1] - ys[k])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior",
                    default="outputs/phase2_npe_subnat_posterior.parquet")
    ap.add_argument("--n-sims", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="outputs/phase6_mechtest_matched")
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
    theta0 = th_post[torch.randint(len(th_post), (args.n_sims,), generator=g)]

    obs = compute_stats(log_poly_o[pf["col"]].to(torch.float64)[None, :],
                        log_total_o[ev_idx].to(torch.float64)[None, :],
                        pf, ev_idx, ev_off, vp, design)
    tgt = {k: float(obs[k]) for k in REPORT}
    print("OBSERVED  " + "  ".join(f"{k}={tgt[k]:.3f}" for k in REPORT),
          flush=True)
    print(f"matching within_sd to the observed {tgt['within_sd']:.3f}\n",
          flush=True)

    def run(sim, coef, f):
        sim.set_coef(coef)
        th = theta0.clone()
        th[:, 1] = th[:, 1] * f                     # tau multiplier
        lps, lts = [], []
        for b in range(0, args.n_sims, args.batch):
            o = sim.simulate(th[b: b + args.batch].to(args.device),
                             subset="All", seed=args.seed + b)
            lps.append(o["poly"][:, pf["col"]].cpu())
            lts.append(o["total"][:, ev_idx].cpu())
        S = compute_stats(torch.cat(lps).to(torch.float64),
                          torch.cat(lts).to(torch.float64),
                          pf, ev_idx, ev_off, vp, design)
        return {k: float(S[k].median()) for k in REPORT}

    rows, out_lines = [], []
    for arm, (cls, coefs) in ARMS.items():
        sim = cls(events, device=args.device)
        for coef in coefs:
            xs, ys, recs = [], [], []
            for f in TAU_MULT:
                m = run(sim, coef, f)
                xs.append(m["within_sd"]); ys.append(m["top_share"])
                recs.append(dict(f=f, **m))
            ts = interp_at(xs, ys, tgt["within_sd"])
            vs = interp_at(xs, [r["vario_short"] for r in recs],
                           tgt["within_sd"])
            rows.append(dict(arm=arm, coef=coef, matched_top_share=ts,
                             matched_vario_short=vs, sweep=recs))
            lab = "baseline" if coef == 0.0 else f"{arm} {coef}"
            out_lines.append((lab, ts, vs))
            print(f"  {lab:<16} within_sd range "
                  f"[{min(xs):.3f}, {max(xs):.3f}]  "
                  f"top_share@matched = "
                  f"{'n/a' if ts is None else f'{ts:.3f}'}", flush=True)

    print(f"\n{'arm':<16}{'top_share@matched':>20}{'vario_short@matched':>22}")
    print("-" * 58)
    print(f"{'OBSERVED':<16}{tgt['top_share']:>20.3f}{tgt['vario_short']:>22.3f}")
    for lab, ts, vs in sorted(
            [r for r in out_lines if r[1] is not None],
            key=lambda r: -r[1]):
        print(f"{lab:<16}{ts:>20.3f}{vs:>22.3f}")

    with open(args.out + ".json", "w") as f:
        json.dump(dict(observed=tgt, rows=rows), f, indent=1)
    print(f"\nwrote {args.out}.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
