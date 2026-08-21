"""Validate the z-marginalised base-space HMC denoiser against exact answers.

Per the project rule that every inference component is checked on tractable
problems before it touches the real observation.

The trick that makes an exact reference possible: an UNTRAINED `MarginalFlow`
is coordinate-wise SEPARABLE. Its spline conditioners have zero-initialised
output layers, so the spline parameters are the same constant whatever the
conditioning half contains; each coupling therefore applies one fixed scalar
monotone function to each transformed coordinate, and the composition is
s_d = psi_d(u_d). It is initialised close to, but not exactly, the identity, so
`psi_d` is read off the flow numerically rather than assumed.

Separability makes the denoising posterior factorise across dimensions, so
p(s_d | y) can be computed to machine precision by 1-D quadrature in u,
weighting N(u_d; 0, 1) by the likelihood at psi_d(u_d). The sampler then has
something it can be wrong against, while still exercising the real code path:
the real flow, the real autograd, the real adaptation.

Checks:
  1. the untrained flow really is separable, and psi read off a grid reproduces
     it on arbitrary inputs (otherwise 4-5 prove nothing)
  2. `log_lik_marginal` equals brute-force enumeration over all 2^D indicators
  3. `z_prob_given_s` equals the exact posterior indicator probability
  4. HMC recovers the quadrature posterior on a tiny-rho mixture target
  5. HMC recovers it at rho0 = 0.1, flags the planted contaminated dims, and
     reports R-hat ~ 1 with a healthy ESS while doing so
  6. the diagnostics themselves: ESS ~ n on iid draws, R-hat large on chains
     deliberately held apart, ESS small on a sticky chain

    python scripts/phase6_hmc_check.py
    python scripts/phase6_hmc_check.py --exact-only  # cheap algebra checks
"""
import argparse
import itertools
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.rnpe import (_determined_by, MarginalFlow,
                             SpikeSlabDenoiser, ess, split_rhat)

FAIL = []
GRID = torch.linspace(-14, 14, 56001, dtype=torch.float64)


def check(name, ok, detail=""):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}"
          f"{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        FAIL.append(name)


def flow_psi(flow):
    """Coordinate maps of a separable flow: (G, D) with column d = psi_d(GRID)."""
    with torch.no_grad():
        u = GRID.float()[:, None].expand(-1, flow.dim).contiguous()
        return flow.push(u).double()


def interp_cols(psi, u):
    """Evaluate psi_d at u[:, d] for every column (linear interpolation)."""
    g = GRID.numpy()
    return torch.stack([
        torch.from_numpy(np.interp(u[:, d].double().numpy(), g,
                                   psi[:, d].numpy()))
        for d in range(u.shape[1])], dim=1)


def quad_posterior(psi, y, rho0, spike_sd, slab_scale):
    """Exact per-dim posterior mean, sd and P(z=1) for a separable flow prior.

    Integrates in u: p(u_d | y) is proportional to N(u_d; 0, 1) * L(psi_d(u_d)),
    so no Jacobian appears and the expectation of s_d is a weighted sum of
    psi_d over the grid.
    """
    y = y.double()
    log_prior = -0.5 * GRID ** 2
    r = y[None, :] - psi
    log_spike = (-0.5 * (r / spike_sd) ** 2 - math.log(spike_sd)
                 - 0.5 * math.log(2 * math.pi) + math.log1p(-rho0))
    log_slab = (-torch.log1p((r / slab_scale) ** 2)
                - math.log(math.pi * slab_scale) + math.log(rho0))
    w = torch.softmax(log_prior[:, None] + torch.logaddexp(log_spike, log_slab),
                      dim=0)
    mean = (w * psi).sum(0)
    sd = (w * (psi - mean[None, :]) ** 2).sum(0).sqrt()
    p1 = (w * torch.sigmoid(log_slab - log_spike)).sum(0)
    return mean, sd, p1


def hmc_vs_quadrature(label, y, rho0, spike_sd, slab_scale, tol, **hmc_kw):
    """Run HMC on a separable-flow target and compare with quadrature."""
    flow = MarginalFlow(dim=y.shape[0]).eval()
    psi = flow_psi(flow)
    den = SpikeSlabDenoiser(flow, y, rho0=rho0, spike_sd=spike_sd,
                            slab_scale=slab_scale)
    t0 = time.time()
    out = den.run_hmc(verbose=False, **hmc_kw)
    print(f"  [{label} sampler time: {(time.time() - t0) / 60:.1f} min]",
          flush=True)
    ref_m, ref_s, ref_p = quad_posterior(psi, y, rho0, spike_sd, slab_scale)
    got_m = out["s"].double().mean(0)
    got_s = out["s"].double().std(0)
    got_p = out["z_prob"].double()
    for nm, e in (("mean", (got_m - ref_m).abs().max()),
                  ("sd", (got_s - ref_s).abs().max()),
                  ("P(z=1)", (got_p - ref_p).abs().max())):
        check(f"{label}: posterior {nm} matches quadrature", float(e) < tol,
              f"max |diff| {float(e):.4f}")
    return out, ref_p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exact-only", action="store_true",
                    help="stop before the long HMC-vs-quadrature checks")
    args = ap.parse_args()
    torch.manual_seed(0)

    # ---- 0. degeneracy decisions require repeated support ------------------
    print("\n0. empirical dependency filter fails toward keeping information")
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    b = rng.normal(size=1000)
    check("independent continuous samples are not called deterministic",
          not _determined_by(a, b))
    check("exact duplicates are detected even when every value is unique",
          _determined_by(a, a.copy()))
    a_rep = np.repeat(np.arange(100), 10)
    check("a supported coarsening is detected",
          _determined_by(a_rep, (a_rep > 40).astype(float)))
    b_bad = (a_rep > 40).astype(float)
    b_bad[1] = 1.0 - b_bad[1]
    check("one recurring-group counterexample rejects determinism",
          not _determined_by(a_rep, b_bad))

    # Direct-count RNPE optionally pairs an event total with a polygon and
    # proposes from a correlated four-component spike/slab mixture. Its density
    # enters the MH correction, so normalisation is a load-bearing exact check.
    qflow = MarginalFlow(dim=2).eval()
    qden = SpikeSlabDenoiser(qflow, torch.tensor([1.0, -1.0]))
    qgrid = torch.linspace(-8, 8, 801)
    q0, q1 = torch.meshgrid(qgrid, qgrid, indexing="ij")
    qv = torch.stack([q0.flatten(), q1.flatten()], dim=1)
    qlog = qden._flip_logq(qv, torch.tensor([0, 1]), 0.2,
                           slab_corr=torch.tensor(0.8))
    qint = float(qlog.exp().sum() * (qgrid[1] - qgrid[0]) ** 2)
    check("correlated mode-jump proposal integrates to one",
          abs(qint - 1.0) < 0.01, f"integral {qint:.6f}")
    # The production repair can instead use a chain-specific Gaussian
    # approximation to p(s_i | s_-i) for its slab proposal.  Its mean affects
    # q in both directions of the exact correction, so broadcasting it across
    # candidates is a particularly easy place to introduce a silent error.
    qline = torch.linspace(-12, 12, 48001)[:, None]
    qcond = qden._flip_logq(
        qline, torch.tensor([0]), 0.2,
        slab_mean=torch.tensor(0.7), slab_sd=torch.tensor(0.35),
        spike_mean=torch.tensor(-0.4), spike_proposal_sd=torch.tensor(0.12))
    qcond_int = float(qcond.exp().sum() * (qline[1] - qline[0]))
    check("conditional mode-jump proposal integrates to one",
          abs(qcond_int - 1.0) < 2e-3,
          f"integral {qcond_int:.6f}")

    # ---- 1. the untrained flow is separable --------------------------------
    print("\n1. untrained MarginalFlow is coordinate-wise separable")
    D = 8
    flow = MarginalFlow(dim=D).eval()
    psi = flow_psi(flow)
    check("psi is not the identity (so it must be measured, not assumed)",
          float((psi - GRID[:, None]).abs().max()) > 1e-4,
          f"max |psi(u) - u| {float((psi - GRID[:, None]).abs().max()):.2e}")
    u1 = torch.randn(256, D) * 2.5
    u2 = torch.randn(256, D) * 2.5
    u2[:, 3] = u1[:, 3]
    with torch.no_grad():
        d1, d2 = flow.push(u1), flow.push(u2)
    check("column 3 of push depends only on column 3 of u",
          torch.allclose(d1[:, 3], d2[:, 3], atol=1e-6),
          f"max |diff| {float((d1[:, 3] - d2[:, 3]).abs().max()):.2e}")
    e = float((interp_cols(psi, u1) - d1.double()).abs().max())
    check("psi read off the grid reproduces push on arbitrary inputs",
          e < 1e-4, f"max |diff| {e:.2e}")
    ug = u1.clone().requires_grad_(True)
    (gr,) = torch.autograd.grad(flow.push_grad(ug).sum(), ug)
    check("push_grad is differentiable with a positive derivative",
          bool(torch.isfinite(gr).all()) and float(gr.min()) > 0,
          f"d s/d u in [{float(gr.min()):.3f}, {float(gr.max()):.3f}]")
    # Load-bearing for the mode-jump move: it proposes in summary space and
    # hands the result back to the base-space HMC kernel through to_base_s, so
    # any round-trip error would accumulate over tens of thousands of swaps.
    rt = float((flow.to_base_s(flow.push(u1)) - u1).abs().max())
    check("to_base_s inverts push exactly", rt < 1e-5, f"max |diff| {rt:.2e}")

    # ---- 2/3. z marginalisation vs brute-force enumeration ------------------
    print("\n2. log_lik_marginal == enumeration over all 2^D indicators")
    rho0, spike_sd, slab_scale = 0.1, 0.05, 1.0
    y = torch.randn(D)
    y[:3] += 4.0                                   # a few contaminated dims
    den = SpikeSlabDenoiser(flow, y, rho0=rho0, spike_sd=spike_sd,
                            slab_scale=slab_scale)
    s_test = torch.randn(D) * 0.5
    terms, per_dim = [], [[] for _ in range(D)]
    for bits in itertools.product([False, True], repeat=D):
        z = torch.tensor(bits)
        log_pz = z.sum() * math.log(rho0) + (~z).sum() * math.log1p(-rho0)
        t = log_pz + den._log_lik(s_test, z, spike_sd)
        terms.append(t)
        for d in range(D):
            if bits[d]:
                per_dim[d].append(t)
    brute = torch.logsumexp(torch.stack(terms), dim=0)
    marg = den.log_lik_marginal(s_test, spike_sd)
    check("marginal == brute force", torch.allclose(brute, marg, atol=1e-5),
          f"{float(brute):.6f} vs {float(marg):.6f}")

    print("\n3. z_prob_given_s == exact conditional indicator probability")
    p1_brute = torch.stack([torch.logsumexp(torch.stack(per_dim[d]), dim=0)
                            - brute for d in range(D)]).exp()
    p1 = den.z_prob_given_s(s_test, spike_sd)
    check("z_prob == brute force", torch.allclose(p1_brute, p1, atol=1e-5),
          f"max |diff| {float((p1_brute - p1).abs().max()):.2e}")

    if args.exact_only:
        print("\n" + ("EXACT CHECKS PASSED" if not FAIL else
                      f"{len(FAIL)} FAILED: " + ", ".join(FAIL)))
        return 1 if FAIL else 0

    # ---- 4. tiny-rho mixture ------------------------------------------------
    # This was historically called "pure spike".  A non-zero Cauchy weight is
    # never literally pure in the tails, however small rho0 is; the exact
    # quadrature below includes that tail and is therefore still a valid
    # sampler check, but not a geometry-only Gaussian control.
    print("\n4. HMC on a tiny-rho spike/slab target")
    torch.manual_seed(4)
    y2 = torch.randn(60) * 1.5
    out, _ = hmc_vs_quadrature("tiny-rho mixture", y2, 1e-9, 0.3, 1.0, tol=0.02,
                               n_draws=1000, warmup=600, chains=8,
                               n_leapfrog=16, spike_sd_init=0.3, n_flip=0,
                               seed=1)
    check("tiny-rho mixture: no divergences", int(out["divergences"].sum()) == 0,
          f"{int(out['divergences'].sum())}")

    # ---- 5. the real target: sharp spike, heavy slab, planted contamination -
    print("\n5. HMC at rho0 = 0.1 with 12 planted contaminated dims")
    torch.manual_seed(5)
    y3 = torch.randn(80)
    y3[:12] += torch.linspace(3.0, 8.0, 12)
    out3, ref_p = hmc_vs_quadrature("mixture", y3, 0.1, 0.05, 1.0, tol=0.05,
                                    n_draws=1500, warmup=800, chains=16,
                                    n_leapfrog=24, seed=2)
    got_p = out3["z_prob"]
    top12 = set(torch.argsort(got_p, descending=True)[:12].tolist())
    ref12 = set(torch.argsort(ref_p, descending=True)[:12].tolist())
    check("flags the dims quadrature flags", len(top12 & ref12) >= 11,
          f"{len(top12 & ref12)}/12 shared with the exact answer")
    check("flags the dims that were actually planted",
          len(top12 & set(range(12))) >= 10,
          f"{len(top12 & set(range(12)))}/12 planted dims recovered")
    rh, es = split_rhat(out3["s_chains"]), ess(out3["s_chains"])
    check("R-hat < 1.01 on every dim", float(rh.max()) < 1.01,
          f"max {float(rh.max()):.4f}")
    check("ESS > 400 on every dim", float(es.min()) > 400,
          f"min {float(es.min()):.0f} of {16 * 1500} draws")
    check("mixture: no divergences", int(out3["divergences"].sum()) == 0,
          f"{int(out3['divergences'].sum())}")
    im = out3["inv_mass"]
    check("mass adaptation found a range of scales",
          float(im.max() / im.min()) > 10,
          f"inv_mass spans {float(im.min()):.2e} to {float(im.max()):.2e}")

    # ---- 6. the diagnostics can fail ---------------------------------------
    print("\n6. diagnostics behave on cases with known answers")
    torch.manual_seed(6)
    iid = torch.randn(4, 3000)
    check("ESS ~ n on iid draws", 0.85 < float(ess(iid)) / 12000 < 1.15,
          f"{float(ess(iid)):.0f} of 12000")
    check("R-hat ~ 1 on iid draws", float(split_rhat(iid)) < 1.01,
          f"{float(split_rhat(iid)):.4f}")
    stuck = torch.randn(4, 3000) * 0.1 + torch.tensor([0., 3., 6., 9.])[:, None]
    check("R-hat large when chains sit apart", float(split_rhat(stuck)) > 2,
          f"{float(split_rhat(stuck)):.2f}")
    # Justifies the 1.01 gate at THIS geometry rather than taking it on
    # convention. Check 5 takes a max over 80 dims, and a max has multiplicity,
    # so the question is what max R-hat looks like when nothing is wrong. The
    # answer is ~1.0005 -- three orders of magnitude inside the gate -- which
    # means a max of 1.0123 there was real residual non-mixing and could not be
    # explained away as the price of taking a maximum.
    null_max = float(split_rhat(torch.randn(16, 1500, 80)).max())
    check("max R-hat over 80 iid dims is far inside the 1.01 gate",
          null_max < 1.002, f"{null_max:.4f} at 16 chains x 1500 draws")
    ar = torch.zeros(4, 3000)
    for t in range(1, 3000):
        ar[:, t] = 0.99 * ar[:, t - 1] + torch.randn(4) * 0.1
    check("ESS small on a sticky chain", float(ess(ar)) < 1200,
          f"{float(ess(ar)):.0f} of 12000")

    print("\n" + ("ALL CHECKS PASSED" if not FAIL else
                  f"{len(FAIL)} FAILED: " + ", ".join(FAIL)))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
