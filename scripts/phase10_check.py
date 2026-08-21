"""Phase 10 -- validate the polygon random effect BEFORE spending a bank on it.

Cheap and decisive, in the spirit of `phase7_grf_check.py`. If any of these
fail, nothing downstream is interpretable:

  1. NESTING. At s_p = 0 the simulator must have the same output law as its null
     model (MortalitySimulator / StudentTSimulator). Tested with a per-event
     two-sample KS, NOT equality: the polygon draw consumes from the RNG stream
     even when multiplied by zero, so a seeded s_p = 0 run is statistically --
     not bit-for-bit -- identical to a seeded npe_subnat run.
  2. STRUCTURE. The effect must be constant within a polygon, independent
     across polygons, and have marginal sd s_p (Gaussian) / heavier tails
     (Student-t).
  3. ASSIGNMENT. Every cell maps to exactly one polygon or to the "rest" slot,
     and uncovered cells get no effect unless --rest-effect.
  4. THE MECHANISM. Raising s_p must CREATE deaths in polygons where the base
     model produces none. This is the whole point of moving the channel to the
     latent scale -- `npe_polyerr` (multiplicative, post hoc) cannot do it, and
     this test is what distinguishes the two.

    python scripts/phase10_check.py
    python scripts/phase10_check.py --draws 4000 --device cuda
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.stats import ks_2samp

from npe_oddrin.config import THETA_REF, resolve_sim_device
from npe_oddrin.data import load_events_cached
from npe_oddrin.latentpoly import (S_P_MAX, LatentPolyPrior,
                                   LatentPolyStudentTSimulator,
                                   LatentPolySimulator, LatentPolyTPrior,
                                   assignment_summary, cell_polygon_index,
                                   latent_shares)
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.simulator import MortalitySimulator

FAILS = []


def check(ok, msg):
    print(f"  [{'ok ' if ok else 'FAIL'}] {msg}", flush=True)
    if not ok:
        FAILS.append(msg)


def nesting(events, device, draws, alpha=0.001):
    """Same output law at s_p = 0 as the null model, per event."""
    for label, null, lp, th in (
            ("Gaussian  (null MortalitySimulator)", MortalitySimulator(events, device=device),
             LatentPolySimulator(events, device=device), THETA_REF.clone()),
            ("Student-t (null StudentTSimulator)", StudentTSimulator(events, device=device),
             LatentPolyStudentTSimulator(events, device=device),
             torch.cat([THETA_REF, torch.tensor([8.0])]))):
        a = null.simulate(th[None, :].expand(draws, -1).contiguous(),
                          subset="All", seed=11)
        b = lp.simulate(torch.cat([th, torch.zeros(1)])[None, :]
                        .expand(draws, -1).contiguous(), subset="All", seed=11)
        # per-event KS on the total, then the smallest p-value over events --
        # a single pooled test would hide one broken event among 170
        ps = [ks_2samp(a["total"][:, k].numpy(), b["total"][:, k].numpy()).pvalue
              for k in range(a["total"].shape[1])]
        # Bonferroni over events: with 170 tests a raw 0.001 fires by chance
        worst = float(np.min(ps))
        n_bad = int(np.sum(np.array(ps) < alpha / len(ps)))
        check(n_bad == 0,
              f"nesting {label}: {n_bad}/{len(ps)} events differ at s_p=0 "
              f"(min p {worst:.2e}, Bonferroni threshold {alpha/len(ps):.2e})")


def structure(events, device, draws):
    lp = LatentPolySimulator(events, device=device)
    lpt = LatentPolyStudentTSimulator(events, device=device)
    i = max(range(len(events)), key=lambda k: events[k].n_poly)
    e = events[i]
    print(f"  probe event {e.name}: J={e.n_cells} P={e.n_poly}", flush=True)
    cp = cell_polygon_index(e, "finest")

    s_p = 0.7
    torch.manual_seed(0)
    th = torch.cat([THETA_REF, torch.tensor([s_p])])[None, :] \
        .expand(draws, -1).contiguous().to(device)
    u = lp._poly_effect(i, th).cpu()

    worst = max((float(u[:, cp == p].std(dim=1).max())
                 for p in range(e.n_poly) if int((cp == p).sum()) > 1),
                default=0.0)
    check(worst < 1e-5, f"u is constant within a polygon (max sd {worst:.2e})")

    rest = cp == e.n_poly
    check(not rest.any() or float(u[:, rest].abs().max()) == 0.0,
          f"cells in no polygon get u = 0 ({int(rest.sum())} such cells)")

    cols = torch.stack([u[:, cp == p][:, 0] for p in range(e.n_poly)
                        if bool((cp == p).any())], dim=1)
    sds = cols.std(dim=0)
    check(abs(float(sds.mean()) - s_p) < 0.05,
          f"marginal sd of u = {float(sds.mean()):.3f} (target {s_p})")

    C = torch.corrcoef(cols.T)
    off = C[~torch.eye(C.shape[0], dtype=bool)].abs()
    chance = 3.5 / np.sqrt(draws)
    check(float(off.mean()) < chance,
          f"u independent across polygons (mean |r| {float(off.mean()):.4f} "
          f"< {chance:.4f})")

    torch.manual_seed(0)
    tht = torch.cat([THETA_REF, torch.tensor([3.0, s_p])])[None, :] \
        .expand(draws, -1).contiguous().to(device)          # nu = 3
    ut = lpt._poly_effect(i, tht).cpu()
    kurt = lambda v: float(((v - v.mean()) ** 4).mean() / v.var() ** 2)
    kg, kt = kurt(cols[:, 0]), kurt(ut[:, cp == 0][:, 0])
    check(kt > 2 * kg,
          f"Student-t effect is heavier tailed (kurtosis {kt:.1f} vs Gaussian "
          f"{kg:.1f})")


def assignment(events):
    a = assignment_summary(events, "finest")
    print(f"  {a['frac_covered']:.3%} of cells in >=1 polygon, "
          f"{a['frac_multi_covered']:.3%} in >1; "
          f"{a['n_events_multi_polygon']} multi-polygon events, "
          f"{a['n_events_single_polygon']} single-polygon", flush=True)
    bad = []
    for e in events:
        idx = cell_polygon_index(e, "finest")
        if int(idx.min()) < 0 or int(idx.max()) > e.n_poly:
            bad.append(e.name)
        # "finest" must pick a polygon no larger than "first" would
        first = cell_polygon_index(e, "first")
        sz = torch.tensor([len(c) for c in e.poly_cell_idx] + [0])
        if bool((sz[idx] > sz[first]).any()):
            bad.append(f"{e.name} (finest picked a larger polygon)")
    check(not bad, f"assignment valid on all {len(events)} events"
                   + (f" -- offenders: {bad[:3]}" if bad else ""))
    check(a["n_events_multi_polygon"] >= 40,
          f"{a['n_events_multi_polygon']} events can identify s_p "
          f"(s_p is invisible on single-polygon events)")


def mechanism(events, device, draws):
    """Does raising s_p create deaths where the base model produces none?

    The claim that distinguishes this from every count-level channel tried so
    far, so it is asserted rather than assumed.
    """
    lp = LatentPolySimulator(events, device=device)
    n = max(draws // 8, 64)
    base = None
    fracs, totals = [], []
    for s_p in (0.0, 0.5, 1.0, 1.5):
        th = torch.cat([THETA_REF, torch.tensor([s_p])])[None, :] \
            .expand(n, -1).contiguous()
        o = lp.simulate(th, subset="All", seed=7, log_scale=False)
        frac = float((o["poly"] > 0).float().mean())
        tot = float(o["total"].sum(dim=1).mean())
        fracs.append(frac)
        totals.append(tot)
        if base is None:
            base = o["poly"]
        # deaths in polygons that were EMPTY in the s_p = 0 run
        created = float(((o["poly"] > 0) & (base <= 0)).float().mean())
        print(f"    s_p={s_p:.1f}: frac polygons with deaths {frac:.4f}, "
              f"mean event total {tot:8.1f}, newly nonzero {created:.4f}",
              flush=True)
    check(fracs[-1] > fracs[0],
          f"raising s_p CREATES deaths in previously empty polygons "
          f"({fracs[0]:.4f} -> {fracs[-1]:.4f} of polygons nonzero)")
    check(all(b >= a - 1e-9 for a, b in zip(fracs, fracs[1:])),
          "the created-deaths fraction is monotone in s_p")


def priors():
    for label, P, dim in (("Gaussian", LatentPolyPrior(), 13),
                          ("Student-t", LatentPolyTPrior(), 14)):
        th = P.sample(20000)
        check(tuple(th.shape) == (20000, dim),
              f"{label} prior samples {tuple(th.shape)}, expected (20000, {dim})")
        s = th[:, -1]
        check(float(s.min()) >= 0.0 and float(s.max()) <= S_P_MAX
              and abs(float(s.mean()) - S_P_MAX / 2) < 0.02,
              f"{label} s_p ~ U(0, {S_P_MAX}): mean {float(s.mean()):.3f}, "
              f"range [{float(s.min()):.3f}, {float(s.max()):.3f}]")
    P = LatentPolyPrior()
    th = P.sample(8)
    bad = th.clone()
    bad[0, -1] = S_P_MAX + 1.0
    check(bool(torch.isfinite(P.log_prob(th)).all())
          and bool(torch.isinf(P.log_prob(bad)[0])),
          "log_prob finite inside the support and -inf outside")

    sh = latent_shares(torch.tensor([[0.5, 1.5, 12.0, 1.4] + [0.0] * 8 + [0.6]]), 12)
    v = {k: float(sh[k]) for k in ("event_share", "poly_share", "local_share")}
    check(abs(sum(v.values()) - 1.0) < 1e-6,
          f"variance shares sum to 1 ({v})")
    check(abs(float(sh["sd_event_eff"]) - np.hypot(0.5, 0.6)) < 1e-5,
          f"sd_event_eff = sqrt(sigma^2 + s_p^2) = {float(sh['sd_event_eff']):.4f}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = resolve_sim_device(args.device)
    events = load_events_cached()
    print(f"device={device} draws={args.draws} events={len(events)}\n", flush=True)

    print("1. nesting at s_p = 0", flush=True)
    nesting(events, device, args.draws)
    print("\n2. effect structure", flush=True)
    structure(events, device, args.draws)
    print("\n3. cell -> polygon assignment", flush=True)
    assignment(events)
    print("\n4. the mechanism: creating deaths where the base model gives none",
          flush=True)
    mechanism(events, device, args.draws)
    print("\n5. priors and diagnostics", flush=True)
    priors()

    print()
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        raise SystemExit(1)
    print("all checks passed -- safe to build the bank")


if __name__ == "__main__":
    main()
