"""Third stage: the same pooled statistics against the theta_ref predictive.

The bank screen (phase6_sumscreen.py) compares the observation to the PRIOR
predictive -- 12 parameters ranging over their full priors. That is the
distribution RNPE's marginal flow q(x) actually learns, so it is the right
reference for "would RNPE flag this". It is also extremely permissive.

This script uses the conditional predictive stored in
``cache/theta_ref_ensemble.pt``.  THETA_REF is a historical plausible/hand-tuned
parameter vector, not the ABC-SMC weighted posterior mean; the cache currently
lacks provenance metadata.  Results are therefore an exploratory local probe,
not evidence about the ABC posterior predictive.  Read it with the prior-bank
screen only to localise which statistics are hard to reproduce near that
particular reference point.

Caveat, and it matters: this conditions on a point estimate, so it ignores
parameter uncertainty and is sharper than a true posterior predictive. It
over-states significance. Use it to rank and to locate, not as a test.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.config import CACHE_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from phase6_sumscreen import (build_design, compute_stats, event_features,
                              polygon_features, variogram_pairs)

torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(CACHE_DIR / "theta_ref_ensemble.pt"))
    ap.add_argument("--bank-stem", default="outputs/phase6_sumscreen")
    ap.add_argument("--out", default="outputs/phase6_sumscreen_ref")
    args = ap.parse_args()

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

    ref = torch.load(args.ref, weights_only=True)
    lp = ref["poly"][:, pf["col"]].to(torch.float64)
    lt = ref["total"][:, ev_idx].to(torch.float64)
    print(f"theta_ref ensemble: {lp.shape[0]} sims", flush=True)

    R = compute_stats(lp, lt, pf, ev_idx, ev_off, vp, design)
    names = list(R)
    o = compute_stats(log_poly_o[pf["col"]].to(torch.float64)[None, :],
                      log_total_o[ev_idx].to(torch.float64)[None, :],
                      pf, ev_idx, ev_off, vp, design)

    bank = json.load(open(args.bank_stem + ".json"))
    bank_q = {r["name"]: r["q_bank"] for r in bank["rows"]}

    rows = []
    for k in names:
        col = R[k]
        col = col[torch.isfinite(col)]
        ov = float(o[k])
        n = len(col)
        q = float((col < ov).to(torch.float64).mean())
        # two-sided tail probability, floored at the ensemble resolution
        p2 = 2 * min(q, 1 - q)
        rows.append(dict(name=k, obs=ov, ref_med=float(col.median()),
                         ref_q01=float(col.quantile(0.01)),
                         ref_q99=float(col.quantile(0.99)),
                         q_ref=q, p_two_sided=max(p2, 1.0 / n),
                         q_prior=bank_q[k],
                         z=(ov - float(col.mean())) / float(col.std().clamp_min(1e-12))))

    hdr = (f"{'statistic':<22}{'obs':>10}{'ref q50':>10}{'ref q01':>10}"
           f"{'ref q99':>10}{'q_ref':>8}{'z':>8}{'q_prior':>9}")
    print("\n" + hdr); print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: abs(r["q_ref"] - 0.5), reverse=True):
        print(f"{r['name']:<22}{r['obs']:>10.3f}{r['ref_med']:>10.3f}"
              f"{r['ref_q01']:>10.3f}{r['ref_q99']:>10.3f}"
              f"{r['q_ref']:>8.4f}{r['z']:>8.2f}{r['q_prior']:>9.4f}")

    n_ext = sum(1 for r in rows if r["q_ref"] < 0.01 or r["q_ref"] > 0.99)
    print(f"\n{n_ext} of {len(rows)} statistics outside the theta_ref 1-99% band")
    with open(args.out + ".json", "w") as f:
        json.dump(dict(n_ref=lp.shape[0], rows=rows), f, indent=1)
    print(f"wrote {args.out}.json")


if __name__ == "__main__":
    main()
