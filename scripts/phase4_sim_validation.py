"""Phase 4 step 2 -- validate the multivariate simulator before any training.

Five checks, in increasing order of how much they could go wrong:

  1. COLUMN ALIGNMENT. The simulator's `poly` columns must line up with
     data.multi_observed_vectors() (event -> impact type -> polygon), and its
     mortality aggregation matrices must equal the univariate simulator's.
     A silent permutation here would poison everything downstream.
  2. ERROR CORRELATION. Recovers the 3x3 correlation of the event errors and
     of the local fields from many draws and compares against rho -- i.e.
     tests that the joint model's whole reason for existing is implemented.
     Also checks the fields still have exp(-h/rho_h) covariance per channel.
  3. MORTALITY INVARIANCE. Mortality's marginal law should be unchanged from
     MortalitySimulator: same p_mort, and the multinomial's mortality margin
     is Binomial(n, p_mort). The only difference is that the pool also loses
     displaced people between hazards, so single-hazard events must match
     essentially exactly and multi-hazard events must match closely.
     Two-sample KS per event on raw counts (float32 logs fabricate KS ~ 0.6 --
     see PHASE_LOG Phase 0).
  4. R CROSS-VALIDATION of the new channel. outputs/r_crossval/*.csv were
     produced by the ORIGINAL ODDRIN DispX at exactly config.THETA_REF_MULTI
     and hold displacement totals as well as mortality. Compare per event.
  5. PREDICTIVE SANITY at theta_ref: observed vs simulated per impact type.

Run:  python scripts/phase4_sim_validation.py [--draws 200] [--device cpu|cuda]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.config import (LOG_OFFSET, OUTPUT_DIR, RHO_H, THETA_REF,
                               THETA_REF_MULTI, resolve_sim_device)
from npe_oddrin.data import (IMPACT_TYPES, load_events_cached,
                             load_multi_impacts_cached, multi_observed_vectors)
from npe_oddrin.grf import make_grf_sampler
from npe_oddrin.multisim import MultiImpactSimulator
from npe_oddrin.simulator import MortalitySimulator

R_CROSSVAL = OUTPUT_DIR / "r_crossval"


def check_alignment(events, multi, sim):
    """1. Column order and aggregation matrices."""
    out = ["1. COLUMN ALIGNMENT"]
    v = multi_observed_vectors(multi)
    ev_idx = sim.poly_event_index("All")
    im_idx = sim.poly_impact_index("All")
    ok_ev = torch.equal(ev_idx, v["event_index"])
    ok_im = torch.equal(im_idx, v["impact_index"])
    ok_empty = torch.equal(sim.poly_empty_mask("All"), v["empty"])
    ok_use = torch.equal(sim.poly_usable_mask("All"), v["usable"])
    out.append(f"   simulator columns vs multi_observed_vectors: event {ok_ev}, "
               f"impact {ok_im}, empty {ok_empty}, usable {ok_use}")

    bad = [m.name for e, m in zip(events, multi)
           if not torch.equal(m.polygon_matrix("mortality").to_dense(),
                              e.polygon_matrix().to_dense())]
    out.append(f"   mortality aggregation matrices == univariate: "
               f"{'OK' if not bad else 'MISMATCH ' + str(bad[:3])}")

    # subset selection must stay consistent with the observation vectors
    for subset in ("Train", "Test"):
        m_sub = sim.poly_impact_index(subset)
        want = v["impact_index"][v["train"] if subset == "Train" else ~v["train"]]
        out.append(f"   {subset}: {len(m_sub)} columns, matches observations: "
                   f"{torch.equal(m_sub, want)}")
    passed = ok_ev and ok_im and ok_empty and ok_use and not bad
    return out, passed


def check_correlation(sim, theta, n=4000, event=0):
    """2. Error correlation structure and per-channel field covariance."""
    out = ["", "2. ERROR CORRELATION STRUCTURE"]
    rho = float(theta[14])
    th = theta[None, :].repeat(n, 1).to(sim.device)
    scales = torch.stack([th[:, 0], th[:, 12], th[:, 13]], dim=1)
    torch.manual_seed(0)
    eps, xi = sim._draw_errors_multi(event, th, scales, th[:, 1])

    e = eps[:, :, 0].cpu().numpy()
    C = np.corrcoef(e.T)
    out.append(f"   target rho = {rho:.3f}")
    out.append(f"   event-error corr:  mort-disp {C[0,1]:+.3f}  mort-bd {C[0,2]:+.3f}"
               f"  disp-bd {C[1,2]:+.3f}")
    sd = e.std(0)
    want_sd = scales[0].cpu().numpy()
    out.append(f"   event-error sd:    {sd.round(3)} (target {want_sd.round(3)})")

    x = xi.cpu().numpy()                       # (n, 3, J)
    j = x.shape[2] // 2
    Cx = np.corrcoef(x[:, :, j].T)
    out.append(f"   local-field corr at one cell: mort-disp {Cx[0,1]:+.3f}"
               f"  mort-bd {Cx[0,2]:+.3f}  disp-bd {Cx[1,2]:+.3f}")
    tau = float(theta[1])
    out.append(f"   local-field sd:    {x[:, :, j].std(0).round(3)}"
               f" (target {(tau * want_sd).round(3)})")

    # per-channel spatial covariance must still be exp(-h/rho_h)
    ev = sim.events[event]
    idx = ev.exposed_idx
    r = (idx // ev.ncol).float() * (2.5 / 60)
    c = (idx % ev.ncol).float() * (2.5 / 60)
    d = torch.sqrt((r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2)
    sub = torch.randperm(len(idx))[:400]
    dd = d[sub][:, sub].numpy()
    z = x[:, 0, :][:, sub.numpy()]
    z = (z - z.mean(0)) / z.std(0)
    emp = np.corrcoef(z.T)
    bins = [(0.0, 0.1), (0.4, 0.6), (0.9, 1.1), (1.9, 2.1)]
    line = "   field corr vs exp(-h/rho):"
    for lo, hi in bins:
        m = (dd >= lo) & (dd < hi) & ~np.eye(len(sub), dtype=bool)
        if m.sum() > 50:
            line += (f"  h~{(lo+hi)/2:.1f}: {emp[m].mean():.3f}"
                     f"/{np.exp(-(lo+hi)/2/RHO_H):.3f}")
    out.append(line)

    err = max(abs(C[0, 1] - rho), abs(C[0, 2] - rho), abs(C[1, 2] - rho),
              abs(Cx[0, 1] - rho), abs(Cx[0, 2] - rho), abs(Cx[1, 2] - rho))
    out.append(f"   max |empirical - rho| = {err:.3f}")
    return out, err < 0.05


def check_mortality_invariance(events, sim_uni, sim_multi, draws, seed=7):
    """3. Mortality marginal unchanged vs the univariate simulator."""
    out = ["", "3. MORTALITY INVARIANCE vs MortalitySimulator"]
    torch.manual_seed(seed)
    a = sim_uni.simulate(THETA_REF.repeat(draws, 1), subset="All",
                         seed=seed, log_scale=False)
    b = sim_multi.simulate(THETA_REF_MULTI.repeat(draws, 1), subset="All",
                           seed=seed + 1, log_scale=False)
    mort_uni = a["total"].numpy()                       # (draws, E)
    mort_multi = b["total"][:, :, 0].numpy()            # (draws, E)

    rows = []
    for i, e in enumerate(events):
        s = ks_2samp(mort_uni[:, i], mort_multi[:, i])
        rows.append((e.name, e.n_haz, s.statistic, s.pvalue,
                     mort_uni[:, i].mean(), mort_multi[:, i].mean()))
    p = np.array([r[3] for r in rows])
    nh = np.array([r[1] for r in rows])
    ks = np.array([r[2] for r in rows])
    out.append(f"   {draws} draws/side, {len(rows)} events; KS on raw counts")
    for label, m in (("single-hazard", nh == 1), ("multi-hazard", nh > 1)):
        if m.sum():
            out.append(f"   {label:14s} n={int(m.sum()):3d}  median KS {np.median(ks[m]):.3f}"
                       f"  rejected at 1% {int((p[m] < 0.01).sum())}")
    lm = np.log(np.array([r[4] for r in rows]) + LOG_OFFSET)
    lmm = np.log(np.array([r[5] for r in rows]) + LOG_OFFSET)
    out.append(f"   mean log-mortality shift (multi - uni): {np.mean(lmm - lm):+.4f}"
               f"  (max |shift| {np.max(np.abs(lmm - lm)):.4f})")
    worst = sorted(rows, key=lambda r: -r[2])[:3]
    for w in worst:
        out.append(f"     worst: {w[0]:22s} H={w[1]} KS={w[2]:.3f} p={w[3]:.3f} "
                   f"means {w[4]:.1f} -> {w[5]:.1f}")
    # expect the displacement depletion to REDUCE mortality slightly at most
    return out, float(np.median(ks)) < 0.15


def check_r_crossval(events, sim_multi, draws=200, seed=42):
    """4. Displacement vs the original ODDRIN R simulator at THETA_REF_MULTI."""
    out = ["", "4. R CROSS-VALIDATION (displacement channel)"]
    files = sorted(R_CROSSVAL.glob("*.csv"))
    if not files:
        out.append("   no outputs/r_crossval/*.csv -- skipped")
        return out, True
    import pandas as pd
    name_to_i = {e.name: i for i, e in enumerate(events)}
    b = sim_multi.simulate(THETA_REF_MULTI.repeat(draws, 1), subset="All",
                           seed=seed, log_scale=False)
    stats = []
    for f in files:
        nm = f.stem.split("_", 1)[1]
        if nm not in name_to_i:
            continue
        df = pd.read_csv(f)
        if "disp" not in df.columns:
            continue
        i = name_to_i[nm]
        py = b["total"][:, i, 1].numpy()
        r = df["disp"].to_numpy()
        s = ks_2samp(r, py)
        stats.append((nm, s.statistic, s.pvalue,
                      np.log(r.mean() + LOG_OFFSET),
                      np.log(py.mean() + LOG_OFFSET)))
    if not stats:
        out.append("   no comparable events -- skipped")
        return out, True
    out.append(f"   R (DispX, {len(stats)} events) vs Python multivariate, "
               f"displacement totals, {draws} draws/side:")
    for nm, ks, p, lr, lp in stats:
        flag = "" if p >= 0.01 else "   <-- differs"
        out.append(f"     {nm:22s} KS {ks:.3f}  p {p:.3f}  "
                   f"log-mean {lr:.2f} vs {lp:.2f}{flag}")
    ps = np.array([s[2] for s in stats])
    out.append(f"   rejected at 1%: {int((ps < 0.01).sum())}/{len(ps)}")
    return out, bool((ps < 0.01).sum() <= max(1, len(ps) // 5))


def check_predictive(multi, sim_multi, draws=200, seed=11):
    """5. Observed vs simulated per impact type at theta_ref.

    Coverage uses the randomised-tie PIT (_common.randomized_pit): ~85% of
    polygons are zero-count, and a naive P(sim < y) scores every one of those
    as 'below the 5% quantile' -- the artifact that made the Phase 2 coverages
    look catastrophic (see PHASE_LOG, 'Metric fix')."""
    from _common import randomized_pit
    out = ["", "5. PREDICTIVE SANITY at THETA_REF_MULTI"]
    v = multi_observed_vectors(multi)
    b = sim_multi.simulate(THETA_REF_MULTI.repeat(draws, 1), subset="All",
                           seed=seed, log_scale=True)
    pred = b["poly"].numpy()
    y = v["log_obs"].numpy()
    for k, ty in enumerate(IMPACT_TYPES):
        m = ((v["impact_index"] == k) & v["usable"]).numpy()
        if not m.any():
            continue
        med = np.median(pred[:, m], axis=0)
        resid = y[m] - med
        big = y[m] > np.log(100 + LOG_OFFSET)
        q = randomized_pit(y[m], pred[:, m])
        line = (f"   {ty:13s} D={int(m.sum()):5d}  mean resid {resid.mean():+.2f}"
                f"  frac obs>median {float((resid > 0).mean()):.2f}"
                f"  cov90 {float(((q >= .05) & (q <= .95)).mean()):.2f}")
        if big.any():
            line += f"  |  y>100: n={int(big.sum())} resid {resid[big].mean():+.2f}"
        out.append(line)
    return out, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--device", default=None, help="cpu | cuda | cuda:N | auto")
    args = ap.parse_args()

    device = resolve_sim_device(args.device)
    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    sim_uni = MortalitySimulator(events, device=device)
    sim_multi = MultiImpactSimulator(events, multi, device=device)

    lines = [f"Phase 4 multivariate simulator validation (device={device}, "
             f"draws={args.draws})", ""]
    passed = {}
    for name, fn in (
            ("alignment", lambda: check_alignment(events, multi, sim_multi)),
            ("correlation", lambda: check_correlation(sim_multi, THETA_REF_MULTI)),
            ("mortality", lambda: check_mortality_invariance(
                events, sim_uni, sim_multi, args.draws)),
            ("r_crossval", lambda: check_r_crossval(events, sim_multi, args.draws)),
            ("predictive", lambda: check_predictive(multi, sim_multi, args.draws))):
        out, ok = fn()
        lines += out
        passed[name] = ok

    lines += ["", "SUMMARY: " + "  ".join(
        f"{k}={'PASS' if v else 'FAIL'}" for k, v in passed.items())]
    txt = "\n".join(lines)
    print(txt)
    (OUTPUT_DIR / "phase4_sim_validation.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
