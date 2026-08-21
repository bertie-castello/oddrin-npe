"""Screen candidate POOLED summary statistics for a low-dimensional RNPE.

Motivation
----------
The 546-coordinate direct-count RNPE has no validated sampler (RNPE_HANDOVER
sections 11-14). A pooled basis -- one number per statistic for the WHOLE train
set, not one per event -- is O(20) dimensional, which removes the sampler and
flow-calibration failure modes at the cost of per-event localisation.

For that to be worth doing, each statistic must (a) be a function of the counts
alone, with all covariates fixed and identical between simulator and reality,
(b) have non-degenerate support under the simulator, (c) not duplicate another
statistic, and (d) ideally NOT be absorbable by moving theta -- a statistic the
12 parameters can reproduce at will cannot evidence misspecification.

This script measures (b), (c), (d) on the base simulation bank and reports the
observed value's position in the bank. It fits nothing and writes no model.

Design notes
------------
* Distances use the simulator's own convention (grf.exact_cov_cholesky): planar
  row/col separation times CELL_RES degrees, no cos(latitude) term. Matching it
  is the point -- these statistics are meant to diagnose rho_h.
* Event-level and within-event statistics are kept strictly separate: sigma
  lives in BETWEEN-event variation, tau and the field live in within-event
  variation after centring on the event mean. Mixing them makes a flag
  unattributable.
* Per-event quantities are averaged with equal weight per event, not per pair.
  One train event has ~100 polygons and would otherwise dominate every pooled
  within-event statistic on its own.
* Robust (quantile-based) scale/skew/kurtosis are used so that "the spread is
  wrong" and "the tails are wrong" are separate coordinates rather than one
  coordinate driven by the same few events.

Usage (pod, CPU -- deliberately does not touch the GPU):
    python scripts/phase6_sumscreen.py --max-sims 245760 --out outputs/sumscreen
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, CELL_RES, LOG_OFFSET
from npe_oddrin.data import load_events_cached, observed_vectors

torch.set_grad_enabled(False)

# polygon max-MMI cut below which the simulator can produce almost nothing
LOW_MMI_CUT = 6.0
# largest count for which float32 log(y+10) still inverts to the exact integer
ROUND_MAX = 2000.0
# variogram bin edges in degrees; rho_h = 1.0 sits inside the middle bin
VARIO_EDGES = (0.0, 0.5, 1.5, 1e9)
VARIO_NAMES = ("vario_short", "vario_mid", "vario_long")


# --------------------------------------------------------------------------
# fixed polygon geometry / covariates (identical for simulator and reality)
# --------------------------------------------------------------------------
def polygon_features(events):
    """Per non-empty TRAIN polygon: event index, pop, max MMI, area, centroid.

    Returned `col` indexes into the bank's concatenated polygon axis, which is
    built over ALL 170 events in project order (data.observed_vectors)."""
    col, ev, pop, mmi_max, mmi_mean, area, crow, ccol = [], [], [], [], [], [], [], []
    offset = 0
    for i, e in enumerate(events):
        if e.flag == "Train":
            mmi_cell = torch.nan_to_num(e.haz_mmi, nan=-1e9).max(dim=1).values  # (J,)
            rows = (e.exposed_idx // e.ncol).to(torch.float64)
            cols = (e.exposed_idx % e.ncol).to(torch.float64)
            for p in range(e.n_poly):
                idx = e.poly_cell_idx[p]
                if len(idx) == 0:                      # empty polygon: no support
                    continue
                col.append(offset + p)
                ev.append(i)
                pop.append(float(e.pop[idx].sum()))
                mmi_max.append(float(mmi_cell[idx].max()))
                mmi_mean.append(float(mmi_cell[idx].clamp_min(0).mean()))
                area.append(len(idx))
                crow.append(float(rows[idx].mean()))
                ccol.append(float(cols[idx].mean()))
        offset += e.n_poly
    f = dict(
        col=torch.tensor(col, dtype=torch.long),
        event=torch.tensor(ev, dtype=torch.long),
        pop=torch.tensor(pop, dtype=torch.float64),
        mmi=torch.tensor(mmi_max, dtype=torch.float64),
        mmi_mean=torch.tensor(mmi_mean, dtype=torch.float64),
        area=torch.tensor(area, dtype=torch.float64),
        row=torch.tensor(crow, dtype=torch.float64),
        col_xy=torch.tensor(ccol, dtype=torch.float64),
    )
    return f


def event_features(events):
    """Per TRAIN event: index, and a fixed exposure offset for the total.

    The offset is log(population in cells at MMI >= 6, + 10). It is a constant
    per event, so subtracting it from log(total+10) does not make the residual
    depend on anything but the counts -- it just removes the part of the
    between-event spread that is pure exposure and would otherwise swamp sigma.
    """
    idx, off = [], []
    for i, e in enumerate(events):
        if e.flag != "Train":
            continue
        mmi_cell = torch.nan_to_num(e.haz_mmi, nan=-1e9).max(dim=1).values
        expo = float(e.pop[mmi_cell >= 6.0].sum())
        idx.append(i)
        off.append(float(np.log(expo + 10.0)))
    return torch.tensor(idx, dtype=torch.long), torch.tensor(off, dtype=torch.float64)


def variogram_pairs(pf):
    """Within-event polygon pairs -> (i, j, event, bin). Equal-weight per event."""
    i_all, j_all, e_all, b_all = [], [], [], []
    for e in pf["event"].unique().tolist():
        m = (pf["event"] == e).nonzero(as_tuple=True)[0]
        if len(m) < 2:
            continue
        ii, jj = torch.triu_indices(len(m), len(m), offset=1)
        a, b = m[ii], m[jj]
        d = CELL_RES * torch.sqrt((pf["row"][a] - pf["row"][b]) ** 2
                                  + (pf["col_xy"][a] - pf["col_xy"][b]) ** 2)
        bin_id = torch.bucketize(d, torch.tensor(VARIO_EDGES[1:-1],
                                                 dtype=torch.float64))
        i_all.append(a); j_all.append(b)
        e_all.append(torch.full((len(a),), e, dtype=torch.long))
        b_all.append(bin_id)
    return (torch.cat(i_all), torch.cat(j_all), torch.cat(e_all), torch.cat(b_all))


# --------------------------------------------------------------------------
# robust moments
# --------------------------------------------------------------------------
def _q(v, p, dim):
    return torch.quantile(v, torch.tensor(p, dtype=v.dtype, device=v.device), dim=dim)


def robust_moments(v, dim):
    """Quantile scale / Bowley skew / Moors kurtosis along `dim`."""
    o = _q(v, [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], dim=dim)
    o1, q1, o3, med, o5, q3, o7 = o[0], o[1], o[2], o[3], o[4], o[5], o[6]
    iqr = (q3 - q1).clamp_min(1e-9)
    scale = q3 - q1
    skew = (q3 + q1 - 2 * med) / iqr
    kurt = ((o7 - o5) + (o3 - o1)) / iqr
    return scale, skew, kurt


def _logit(p, n):
    lo = 0.5 / n
    return torch.log(p.clamp(lo, 1 - lo) / (1 - p.clamp(lo, 1 - lo)))


def _ols_coefs(X, Y):
    """Y: (B, n) responses. Returns (B, k) coefficients for fixed design X (n, k)."""
    XtX = X.T @ X
    P = torch.linalg.solve(XtX, X.T)          # (k, n)
    return Y @ P.T


# --------------------------------------------------------------------------
# the statistics
# --------------------------------------------------------------------------
def compute_stats(lp, lt, pf, ev_idx, ev_off, vp, design):
    """lp: (B, K) log(poly+10); lt: (B, E_train) log(total+10). -> dict name->(B,)"""
    B = lp.shape[0]
    y = (lp.exp() - LOG_OFFSET).clamp_min(0.0)                    # counts
    K = lp.shape[1]
    out = {}

    mmi = pf["mmi"]
    logpop = torch.log(pf["pop"].clamp_min(1e-3))
    logarea = torch.log(pf["area"])

    # ---- fragility curve -------------------------------------------------
    tot_deaths = y.sum(1).clamp_min(1e-6)
    out["mmi_of_deaths"] = (y * mmi).sum(1) / tot_deaths
    lograte = torch.log(y + 0.5) - logpop                          # (B, K)
    # Polygon max-MMI is +0.66 correlated with log area and +0.53 with log
    # population: a large polygon almost surely contains one strongly shaken
    # cell, so max-MMI partly encodes "this polygon is big" while most of its
    # people sit at lower intensity. Regressing on max-MMI alone therefore
    # measures geometry as much as fragility -- it turned the observed slope
    # negative. Both scale controls are mandatory here.
    c_lin = _ols_coefs(design["ctrl"], lograte)
    out["rate_mmi_slope"] = c_lin[:, 1]
    out["rate_pop_slope"] = c_lin[:, 2]
    c_quad = _ols_coefs(design["ctrl_quad"], lograte)
    out["rate_mmi_curv"] = c_quad[:, 2]

    # ---- level (the quantity that actually underpredicts) -----------------
    # Deliberately separate from event_scale/within_sd: those are spreads and
    # are invariant to a shift, so without these two coordinates the basis
    # cannot see a systematic level error at all.
    ev_res = lt - ev_off[None, :]
    out["event_level"] = ev_res.mean(1)
    out["poly_level"] = lp.mean(1)

    # ---- event-wide error (BETWEEN events) -------------------------------
    sc, sk, ku = robust_moments(ev_res, dim=1)
    out["event_scale"] = sc
    out["event_skew"] = sk
    out["event_kurt"] = ku

    # ---- local error (WITHIN events, event-centred) ----------------------
    ev_of_poly = pf["event_local"]                                 # 0..E_train-1
    n_ev = int(ev_of_poly.max()) + 1
    cnt = torch.zeros(n_ev, dtype=lp.dtype).scatter_add_(
        0, ev_of_poly, torch.ones(K, dtype=lp.dtype))
    s = torch.zeros(B, n_ev, dtype=lp.dtype).index_add_(1, ev_of_poly, lp)
    mean_ev = s / cnt.clamp_min(1)
    cen = lp - mean_ev[:, ev_of_poly]                              # (B, K)

    multi = cnt >= 2
    ss = torch.zeros(B, n_ev, dtype=lp.dtype).index_add_(1, ev_of_poly, cen ** 2)
    sd_ev = torch.sqrt(ss / (cnt - 1).clamp_min(1))
    out["within_sd"] = sd_ev[:, multi].mean(1)

    i, j, ep, bn = vp
    half_sq = 0.5 * (cen[:, i] - cen[:, j]) ** 2                   # (B, n_pairs)
    for b, name in enumerate(VARIO_NAMES):
        sel = bn == b
        if not bool(sel.any()):
            continue
        # equal weight per event: per-event mean first, then mean over events
        e_sel = ep[sel]
        uniq, inv = torch.unique(e_sel, return_inverse=True)
        nper = torch.zeros(len(uniq), dtype=lp.dtype).scatter_add_(
            0, inv, torch.ones(len(e_sel), dtype=lp.dtype))
        acc = torch.zeros(B, len(uniq), dtype=lp.dtype).index_add_(
            1, inv, half_sq[:, sel])
        out[name] = (acc / nper).mean(1)

    pm = multi[ev_of_poly]                                          # polygons in multi events
    absc = cen.abs()
    out["area_disp_slope"] = _ols_coefs(design["area_lin"], absc[:, pm])[:, 1]

    # ---- omitted polygon-level / reporting error -------------------------
    isz = (y < 0.5).to(lp.dtype)
    nz = 1.0 - isz
    out["zero_share"] = _logit(isz.mean(1), K)
    n_z = isz.sum(1).clamp_min(1e-6)
    n_nz = nz.sum(1).clamp_min(1e-6)
    gap = (nz * mmi).sum(1) / n_nz - (isz * mmi).sum(1) / n_z
    out["zero_mmi_gap"] = torch.where((isz.sum(1) > 0) & (nz.sum(1) > 0),
                                      gap, torch.full_like(gap, float("nan")))

    resid = lp - _ols_coefs(design["ctrl"], lp) @ design["ctrl"].T
    _, rsk, rku = robust_moments(resid, dim=1)
    out["resid_skew"] = rsk
    out["resid_kurt"] = rku
    out["disp_pop_slope"] = _ols_coefs(design["disp"], resid.abs())[:, 1]

    # Roundness is only recoverable where float32 log(y+10) inverts to the exact
    # integer: at y ~ 1e6 the float32 mantissa already costs ~1 death, which
    # would erase the very structure this statistic looks for. Restrict both
    # numerator and denominator to the safe range.
    safe = (y >= 0.5) & (y < ROUND_MAX)
    rounded = (safe & ((y.round() % 10) == 0)).to(lp.dtype)
    n_safe = safe.to(lp.dtype).sum(1).clamp_min(1e-6)
    out["round_share"] = _logit(rounded.sum(1) / n_safe, K)

    # ---- structural ------------------------------------------------------
    low = (mmi < LOW_MMI_CUT).to(lp.dtype)
    out["low_mmi_death_share"] = _logit((y * low).sum(1) / tot_deaths, K)

    # ---- concentration / coverage ---------------------------------------
    big = torch.full((B, n_ev), -1e30, dtype=lp.dtype)
    big.scatter_reduce_(1, ev_of_poly[None, :].expand(B, -1), y,
                        reduce="amax", include_self=True)
    sum_ev = torch.zeros(B, n_ev, dtype=lp.dtype).index_add_(1, ev_of_poly, y)
    # top_share is 0/0 for an event with no deaths at all, and ~40% of
    # multi-polygon events are dead under the fitted posterior (24% in the real
    # data). Averaging that undefined ratio made the statistic depend on float
    # noise -- rounding the counts moved the baseline from 0.472 to 0.003.
    # Restrict the average to events with at least one death.
    alive = (sum_ev > 0.5) & multi[None, :]
    w = alive.to(lp.dtype)
    nw = w.sum(1)
    share = big / sum_ev.clamp_min(1.0)
    ts = _logit((share * w).sum(1) / nw.clamp_min(1.0), K)
    out["top_share"] = torch.where(nw > 0, ts, torch.full_like(ts, float("nan")))
    # The dead fraction itself was hiding inside the broken statistic and
    # carries its own signal: it is an EVENT-level zero rate, distinct from the
    # polygon-level `zero_share`.
    out["dead_event_share"] = _logit(1.0 - nw / float(int(multi.sum())), K)
    # `total_poly_gap` (mean log ratio of reported total to polygon sum) was
    # dropped: ODDRIN's retrieveTotalImpact DEFINES the total as the polygon
    # sum when no 'total' polygon exists, so the observed gap is 0 by
    # construction. It measured the data pipeline, not the model.
    return out


def build_design(pf):
    K = len(pf["mmi"])
    one = torch.ones(K, dtype=torch.float64)
    mmi = pf["mmi"]
    logpop = torch.log(pf["pop"].clamp_min(1e-3))
    logarea = torch.log(pf["area"])
    pm = pf["multi_mask"]
    return {
        # every rate/dispersion regression carries the two scale controls, so
        # no coefficient is a disguised measure of polygon geometry
        "ctrl": torch.stack([one, mmi, logpop, logarea], 1),
        "ctrl_quad": torch.stack([one, mmi, mmi ** 2, logpop, logarea], 1),
        "disp": torch.stack([one, logpop, logarea], 1),
        "area_lin": torch.stack([one[pm], logarea[pm], logpop[pm]], 1),
    }


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sims", type=int, default=245760)
    ap.add_argument("--bank-dir", default=str(CACHE_DIR / "simbank"))
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--out", default="outputs/sumscreen")
    args = ap.parse_args()

    t0 = time.time()
    events = load_events_cached()
    log_total_o, log_poly_o, poly_ev, poly_empty, tr_ev, tr_poly = observed_vectors(events)

    pf = polygon_features(events)
    ev_idx, ev_off = event_features(events)
    remap = torch.full((len(events),), -1, dtype=torch.long)
    remap[ev_idx] = torch.arange(len(ev_idx))
    pf["event_local"] = remap[pf["event"]]
    cnt = torch.bincount(pf["event_local"], minlength=len(ev_idx))
    pf["multi_mask"] = (cnt >= 2)[pf["event_local"]]
    vp = variogram_pairs(pf)
    design = build_design(pf)

    n_poly, n_ev = len(pf["col"]), len(ev_idx)
    print(f"train events {n_ev}, non-empty train polygons {n_poly}, "
          f"multi-polygon events {int((cnt >= 2).sum())}", flush=True)
    for b, name in enumerate(VARIO_NAMES):
        sel = vp[3] == b
        print(f"  {name}: {int(sel.sum())} pairs over "
              f"{len(vp[2][sel].unique())} events", flush=True)

    # observation
    lp_o = log_poly_o[pf["col"]].to(torch.float64)[None, :]
    lt_o = log_total_o[ev_idx].to(torch.float64)[None, :]
    obs = compute_stats(lp_o, lt_o, pf, ev_idx, ev_off, vp, design)
    names = [k for k in obs]

    # bank, in sim-chunks
    files = sorted(Path(args.bank_dir).glob("chunk_*.pt"))
    files = files[: (args.max_sims + simbank.CHUNK - 1) // simbank.CHUNK]
    print(f"bank {args.bank_dir}: {len(files)} chunks", flush=True)

    acc = {k: [] for k in names}
    thetas = []
    buf_p, buf_t, have = [], [], 0
    def flush():
        nonlocal buf_p, buf_t, have
        if not have:
            return
        lp = torch.cat(buf_p).to(torch.float64)
        lt = torch.cat(buf_t).to(torch.float64)
        s = compute_stats(lp, lt, pf, ev_idx, ev_off, vp, design)
        for k in names:
            acc[k].append(s[k].to(torch.float32))
        buf_p, buf_t, have = [], [], 0

    for n, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        thetas.append(c["theta"])
        buf_p.append(c["poly"][:, pf["col"]])
        buf_t.append(c["total"][:, ev_idx])
        have += len(c["theta"])
        if have >= args.chunk:
            flush()
        if (n + 1) % 60 == 0:
            print(f"  {n+1}/{len(files)} chunks, {time.time()-t0:.0f}s", flush=True)
    flush()

    theta = torch.cat(thetas).to(torch.float64)
    S = torch.stack([torch.cat(acc[k]).to(torch.float64) for k in names], 1)  # (N, D)
    N, D = S.shape
    print(f"bank stats: {N} sims x {D} statistics, {time.time()-t0:.0f}s", flush=True)

    # ---- theta-absorbability: R^2 of stat ~ [1, theta, theta^2] ----------
    X = torch.cat([torch.ones(N, 1, dtype=torch.float64), theta, theta ** 2], 1)
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-12)
    X[:, 0] = 1.0
    finite = torch.isfinite(S).all(0)
    Sf = torch.nan_to_num(S, nan=0.0)
    beta = torch.linalg.lstsq(X, Sf).solution
    fit = X @ beta
    ss_res = ((Sf - fit) ** 2).sum(0)
    ss_tot = ((Sf - Sf.mean(0)) ** 2).sum(0).clamp_min(1e-30)
    r2 = (1 - ss_res / ss_tot).clamp(0, 1)

    o = torch.tensor([float(obs[k]) for k in names], dtype=torch.float64)
    q_bank = (S < o[None, :]).to(torch.float64).mean(0)
    q_cond = (fit < o[None, :]).to(torch.float64).mean(0)

    corr = torch.corrcoef(torch.nan_to_num(S, nan=0.0).T)
    corr.fill_diagonal_(0.0)
    worst = corr.abs().max(1)

    rows = []
    for d, k in enumerate(names):
        col = S[:, d]
        col = col[torch.isfinite(col)]
        modal = float((col == col.mode().values).to(torch.float64).mean()) if len(col) else 1.0
        rows.append(dict(
            name=k, obs=float(o[d]),
            bank_mean=float(col.mean()), bank_sd=float(col.std()),
            bank_q01=float(col.quantile(0.01)), bank_q50=float(col.quantile(0.5)),
            bank_q99=float(col.quantile(0.99)),
            q_bank=float(q_bank[d]), q_cond=float(q_cond[d]),
            r2_theta=float(r2[d]), modal_frac=modal,
            nan_frac=float((~torch.isfinite(S[:, d])).to(torch.float64).mean()),
            max_abs_corr=float(worst.values[d]),
            corr_with=names[int(worst.indices[d])]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".json", "w") as f:
        json.dump(dict(n_sims=N, n_stats=D, bank_dir=args.bank_dir,
                       n_train_events=n_ev, n_train_polygons=n_poly,
                       rows=rows,
                       corr=corr.tolist(), names=names), f, indent=1)
    torch.save({"S": S.to(torch.float32), "theta": theta.to(torch.float32),
                "obs": o.to(torch.float32), "names": names}, str(out) + ".pt")

    hdr = (f"{'statistic':<22}{'obs':>10}{'bank q50':>10}{'q_bank':>8}"
           f"{'q_cond':>8}{'R2(th)':>8}{'|r|max':>8}  partner")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: abs(r["q_bank"] - 0.5), reverse=True):
        print(f"{r['name']:<22}{r['obs']:>10.3f}{r['bank_q50']:>10.3f}"
              f"{r['q_bank']:>8.4f}{r['q_cond']:>8.4f}{r['r2_theta']:>8.3f}"
              f"{r['max_abs_corr']:>8.3f}  {r['corr_with']}")
    print(f"\nwrote {out}.json / {out}.pt   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
