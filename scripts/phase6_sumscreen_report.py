"""Second stage of the pooled-summary screen: support, absorbability, redundancy.

Reads the artefacts written by phase6_sumscreen.py. Adds three things the first
stage could not report cleanly:

1. `z_gap` -- a structural-incompatibility measure that does NOT suffer the
   confound in the raw `q_cond` column. A statistic that theta cannot move at
   all has a near-constant fitted mean, so the observation lands at an extreme
   of the fitted range automatically; `q_cond` alone therefore reads as
   "structural" precisely when the fit is uninformative. `z_gap` instead asks
   how far the observation lies OUTSIDE the achievable range of E[stat | theta],
   measured in units of the residual (fixed-theta) spread. Zero means some
   theta in the prior puts the statistic's mean on the observation.

2. A greedy non-redundant subset at a correlation ceiling, so the proposed
   RNPE basis is chosen by measurement rather than by taste.

3. A Gaussian-copula leave-one-out conditional quantile: how surprising each
   statistic is GIVEN the other statistics. This is a cheap preview of the only
   thing RNPE buys over marginal bank quantiles -- joint structure. It is an
   approximation (Gaussian dependence after a rank transform), used to decide
   whether the joint story differs from the marginal one, not as a result.
"""
import argparse
import json
from pathlib import Path

import torch

torch.set_grad_enabled(False)


def gaussianise(S, o):
    """Rank-transform each bank column to N(0,1); place obs on the same scale."""
    N, D = S.shape
    Z = torch.empty_like(S)
    zo = torch.empty(D, dtype=S.dtype)
    for d in range(D):
        col = S[:, d]
        r = torch.argsort(torch.argsort(col)).to(S.dtype)
        p = (r + 0.5) / N
        Z[:, d] = torch.erfinv(2 * p - 1) * (2 ** 0.5)
        q = (col < o[d]).to(S.dtype).mean().clamp(0.5 / N, 1 - 0.5 / N)
        zo[d] = torch.erfinv(2 * q - 1) * (2 ** 0.5)
    return Z, zo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="outputs/phase6_sumscreen")
    ap.add_argument("--corr-max", type=float, default=0.90)
    args = ap.parse_args()

    d = torch.load(args.stem + ".pt", weights_only=False)
    meta = json.load(open(args.stem + ".json"))
    S = d["S"].to(torch.float64)
    theta = d["theta"].to(torch.float64)
    o = d["obs"].to(torch.float64)
    names = d["names"]
    N, D = S.shape
    rows = {r["name"]: r for r in meta["rows"]}

    # ---- absorbability: how far outside the theta-achievable range is obs? ----
    X = torch.cat([torch.ones(N, 1, dtype=S.dtype), theta, theta ** 2], 1)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-12)
    X = (X - mu) / sd
    X[:, 0] = 1.0
    Sf = torch.nan_to_num(S, nan=0.0)
    fit = X @ torch.linalg.lstsq(X, Sf).solution
    resid_sd = (Sf - fit).std(0)
    lo = fit.quantile(0.005, dim=0)
    hi = fit.quantile(0.995, dim=0)
    gap = torch.maximum(lo - o, o - hi).clamp_min(0.0)
    z_gap = gap / resid_sd.clamp_min(1e-12)

    # ---- joint: leave-one-out conditional quantile under a Gaussian copula ---
    Z, zo = gaussianise(S, o)
    C = torch.corrcoef(Z.T)
    C = C + 1e-6 * torch.eye(D, dtype=C.dtype)
    P = torch.linalg.inv(C)
    cond_mu = -(P @ zo - P.diagonal() * zo) / P.diagonal()
    cond_sd = (1.0 / P.diagonal()).sqrt()
    z_cond = (zo - cond_mu) / cond_sd
    q_cond_joint = 0.5 * (1 + torch.erf(z_cond / (2 ** 0.5)))
    maha = float(zo @ P @ zo)

    # ---- greedy non-redundant subset ---------------------------------------
    Cs = torch.corrcoef(torch.nan_to_num(S, nan=0.0).T).abs()
    # rank by diagnostic interest: extremeness of the marginal bank quantile
    interest = torch.tensor([abs(rows[n]["q_bank"] - 0.5) for n in names],
                            dtype=S.dtype)
    order = torch.argsort(interest, descending=True).tolist()
    keep = []
    for i in order:
        if all(float(Cs[i, j]) <= args.corr_max for j in keep):
            keep.append(i)
    keep_names = [names[i] for i in keep]

    hdr = (f"{'statistic':<22}{'q_bank':>8}{'R2(th)':>8}{'z_gap':>8}"
           f"{'q|rest':>9}{'atom':>7}{'nan':>6}  {'keep':>4}")
    print(hdr); print("-" * len(hdr))
    idx = sorted(range(D), key=lambda i: abs(float(q_cond_joint[i]) - 0.5),
                 reverse=True)
    for i in idx:
        r = rows[names[i]]
        print(f"{names[i]:<22}{r['q_bank']:>8.4f}{r['r2_theta']:>8.3f}"
              f"{float(z_gap[i]):>8.2f}{float(q_cond_joint[i]):>9.4f}"
              f"{r['modal_frac']:>7.3f}{r['nan_frac']:>6.3f}"
              f"{('  yes' if i in keep else '   -'):>6}")

    print(f"\njoint Mahalanobis (Gaussian copula, D={D}): {maha:.1f}"
          f"   E[chi2]={D}, sd={(2*D)**0.5:.1f}"
          f"   -> {(maha - D) / (2*D)**0.5:+.1f} sd")
    print(f"non-redundant subset at |r| <= {args.corr_max}: "
          f"{len(keep_names)} statistics")
    print("  " + ", ".join(keep_names))


if __name__ == "__main__":
    main()
