"""Fourth stage: the pooled statistics against a full POSTERIOR predictive.

phase6_sumscreen_ref.py conditions on one historical hand-tuned parameter
vector, so its bands ignore parameter uncertainty and are too narrow. This
script instead draws theta from a saved NPE posterior over the
real observation and simulates one dataset per draw, so the reference is

    p(x | y_obs) = \\int p(x | theta) p(theta | y_obs) d theta

which is the honest comparison: a statistic outside THIS band is one the fitted
model cannot reproduce even after allowing for how uncertain the fit is.

Reads posterior draws from the parquet files phase2/phase4/phase5 already
write (one column of 12-vectors). Simulation is the expensive part and runs on
the GPU.

    python scripts/phase6_sumscreen_post.py --posterior outputs/phase2_npe_subnat_posterior.parquet \\
        --n-sims 4096 --device cuda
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

from npe_oddrin.config import CACHE_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from _phase5 import VARIANTS
from phase6_sumscreen import (build_design, compute_stats, event_features,
                              polygon_features, variogram_pairs)

torch.set_grad_enabled(False)


def load_theta(path):
    d = pd.read_parquet(path)
    if d.shape[1] == 1 and d.dtypes.iloc[0] == object:
        v = np.stack(d[d.columns[0]].to_numpy())
    else:
        v = d.to_numpy()
    return torch.tensor(v, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior",
                    default="outputs/phase2_npe_subnat_posterior.parquet")
    ap.add_argument("--n-sims", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="base",
                    help="simulator that generated/trained the posterior; this "
                         "must be supplied for non-base checkpoints")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--bank-stem", default="outputs/phase6_sumscreen")
    ap.add_argument("--label", default="npe_subnat")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/phase6_sumscreen_post_{args.label}"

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

    th_post = load_theta(args.posterior)
    sim_cls, _, _, sim_dim, _, _ = VARIANTS[args.variant]
    if th_post.shape[1] != sim_dim:
        raise SystemExit(
            f"posterior has {th_post.shape[1]} parameters but variant "
            f"{args.variant!r} expects {sim_dim}; refusing a wrong-simulator PPC")
    g = torch.Generator().manual_seed(args.seed)
    pick = torch.randint(len(th_post), (args.n_sims,), generator=g)
    theta = th_post[pick]                       # theta ~ p(theta | y_obs)
    print(f"posterior {args.posterior}: {len(th_post)} draws -> "
          f"{args.n_sims} simulations on {args.device}", flush=True)
    names12 = ["sigma", "tau", "mu", "kappa"]
    print("  posterior mean " + "  ".join(
        f"{n}={float(th_post[:, i].mean()):.3f}" for i, n in enumerate(names12)),
        flush=True)

    sim = sim_cls(events, device=args.device)
    lps, lts = [], []
    for b in range(0, args.n_sims, args.batch):
        chunk = theta[b: b + args.batch].to(args.device)
        o = sim.simulate(chunk, subset="All", seed=args.seed + b)
        lps.append(o["poly"][:, pf["col"]].cpu())
        lts.append(o["total"][:, ev_idx].cpu())
        if (b // args.batch) % 4 == 0:
            print(f"  {b + len(chunk)}/{args.n_sims}  {time.time()-t0:.0f}s",
                  flush=True)
    lp = torch.cat(lps).to(torch.float64)
    lt = torch.cat(lts).to(torch.float64)
    print(f"simulated {lp.shape[0]} in {time.time()-t0:.0f}s", flush=True)

    P = compute_stats(lp, lt, pf, ev_idx, ev_off, vp, design)
    names = list(P)
    o = compute_stats(log_poly_o[pf["col"]].to(torch.float64)[None, :],
                      log_total_o[ev_idx].to(torch.float64)[None, :],
                      pf, ev_idx, ev_off, vp, design)

    bank = {r["name"]: r["q_bank"] for r in
            json.load(open(args.bank_stem + ".json"))["rows"]}
    ref = {}
    rp = Path("outputs/phase6_sumscreen_ref.json")
    if rp.exists():
        ref = {r["name"]: r["q_ref"] for r in json.load(open(rp))["rows"]}

    rows = []
    for k in names:
        col = P[k][torch.isfinite(P[k])]
        ov = float(o[k])
        q = float((col < ov).to(torch.float64).mean())
        rows.append(dict(name=k, obs=ov, post_med=float(col.median()),
                         post_q01=float(col.quantile(0.01)),
                         post_q99=float(col.quantile(0.99)),
                         q_post=q, n=len(col),
                         z=(ov - float(col.mean())) / float(col.std().clamp_min(1e-12)),
                         q_prior=bank.get(k, float("nan")),
                         q_ref=ref.get(k, float("nan"))))

    hdr = (f"{'statistic':<22}{'obs':>10}{'post q50':>10}{'post 1-99%':>22}"
           f"{'q_post':>8}{'z':>8}{'q_ref':>8}{'q_prior':>9}")
    print("\n" + hdr); print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: abs(r["q_post"] - 0.5), reverse=True):
        print(f"{r['name']:<22}{r['obs']:>10.3f}{r['post_med']:>10.3f}"
              f"   [{r['post_q01']:+8.3f},{r['post_q99']:+8.3f}]"
              f"{r['q_post']:>8.4f}{r['z']:>8.2f}{r['q_ref']:>8.3f}"
              f"{r['q_prior']:>9.3f}")

    n_ext = sum(1 for r in rows if r["q_post"] < 0.01 or r["q_post"] > 0.99)
    print(f"\n{n_ext} of {len(rows)} statistics outside the POSTERIOR "
          f"predictive 1-99% band  ({time.time()-t0:.0f}s)")
    with open(out + ".json", "w") as f:
        json.dump(dict(posterior=args.posterior, variant=args.variant,
                       simulator=type(sim).__name__, n_sims=args.n_sims,
                       rows=rows), f, indent=1)
    print(f"wrote {out}.json")


if __name__ == "__main__":
    main()
