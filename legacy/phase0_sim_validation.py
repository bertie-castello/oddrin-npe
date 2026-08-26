"""Phase 0 -- validate the fixed mortality simulator.

1. Predictive check at the reference theta (approx. ABC-SMC posterior mean):
   simulate an ensemble, compare per-event totals and per-polygon mortality
   against observations. Under a *well-specified* model this should track the
   diagonal much better than the failed NPE baseline; remaining misfit at
   large polygons is the misspecification signal Phase 1 will quantify.

2. Fixed vs legacy simulator comparison at the same theta: quantifies how
   much the GRF bugs (wrong spectrum, wrong length scale, re-standardisation)
   and the count truncation moved the data distribution. The legacy grid-
   lookup bug (grids[event_id-1]) cannot even run against the local export
   (indices out of range for ~80 events), so the legacy variant here uses the
   correct grid dims -- i.e. this comparison *understates* the original bugs.

Outputs:
    outputs/phase0_sim_predcheck.png
    outputs/phase0_sim_fixed_vs_legacy.png
    outputs/phase0_sim_metrics.txt
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR, THETA_REF
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.grf import legacy_grf
from npe_oddrin.simulator import MortalitySimulator

B = 256


class LegacySimulator(MortalitySimulator):
    """Original scripts' behaviour, minus the grid-lookup crash:
    legacy GRF (1D radial spectrum, length 0.5, re-standardised, unpadded),
    interaction = product of standardised main effects, no MMI threshold,
    fractional binomial counts (torch floors them)."""

    def __init__(self, events):
        super().__init__(events, use_legacy_interaction=True,
                         apply_mmi_threshold=False)
        for e, prep in zip(events, self._prep):
            prep["pop_rounded"] = e.pop.clamp_min(0.0)   # un-rounded, floored by torch

    def _grf_for(self, i):
        if i not in self._grf:
            e = self.events[i]

            class _Legacy:
                def __init__(self, nrow, ncol, flat_idx):
                    self.nrow, self.ncol, self.flat_idx = nrow, ncol, flat_idx

                def draw(self, n):
                    fields = torch.stack([legacy_grf((self.nrow, self.ncol))
                                          for _ in range(n)])
                    return fields.reshape(n, -1)[:, self.flat_idx]

            self._grf[i] = _Legacy(e.nrow, e.ncol, e.exposed_idx)
        return self._grf[i]


def pseudo_log(x):
    return np.where(x < 1, 0, np.log10(np.maximum(x, 1)))


def scatter_with_ci(ax, y_obs_log, pred_log, train_mask, title):
    y = np.exp(y_obs_log) - LOG_OFFSET
    pr = np.exp(pred_log) - LOG_OFFSET
    med = np.median(pr, axis=0)
    lo, hi = np.quantile(pr, 0.05, axis=0), np.quantile(pr, 0.95, axis=0)
    for mask, color, label in [(train_mask, "tab:blue", "Train"),
                               (~train_mask, "tab:red", "Test")]:
        ax.errorbar(pseudo_log(y[mask]), pseudo_log(med[mask]),
                    yerr=[np.abs(pseudo_log(med[mask]) - pseudo_log(lo[mask])),
                          np.abs(pseudo_log(hi[mask]) - pseudo_log(med[mask]))],
                    fmt="o", ms=3.5, color=color, ecolor=color, alpha=0.45,
                    capsize=2, lw=0.8, label=label)
    lim = [0, 5.2]
    ax.plot(lim, lim, "k--", lw=1)
    ticks = np.array([0, 10, 100, 1000, 10000, 100000])
    ax.set_xticks(pseudo_log(ticks)); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=8)
    ax.set_yticks(pseudo_log(ticks)); ax.set_yticklabels([f"{t:,}" for t in ticks], fontsize=8)
    ax.set_xlabel("Observed mortality"); ax.set_ylabel("Predictive median (theta_ref)")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=8)


def metrics(y, pred, mask, label, fh):
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    resid = yv - med
    q = (p < yv[None, :]).mean(axis=0)
    big = yv > np.log(100 + LOG_OFFSET)
    lines = [
        f"--- {label} (n={mask.sum()}) ---",
        f"mean(obs - median_pred) log(y+10):       {resid.mean():+.3f}",
        f"frac obs > predictive median:            {(resid > 0).mean():.3f}",
        f"90% band coverage (q in [.05,.95]):      {((q >= 0.05) & (q <= 0.95)).mean():.3f}",
        f"[y>100] mean resid: {resid[big].mean():+.3f}; frac above median: {(resid[big] > 0).mean():.3f}" if big.any() else "",
    ]
    txt = "\n".join(l for l in lines if l)
    print(txt); fh.write(txt + "\n\n")


def main():
    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    y_tot, y_pol = log_total.numpy(), log_poly.numpy()
    tr_ev, tr_pol = train_ev.numpy(), train_poly.numpy()

    sim = MortalitySimulator(events)
    torch.manual_seed(42)
    t0 = time.time()
    out = sim.simulate(THETA_REF.expand(B, 12), subset="All")
    print(f"fixed simulator: {B} sims x 170 events in {time.time()-t0:.1f}s")
    pred_tot, pred_pol = out["total"].numpy(), out["poly"].numpy()

    leg = LegacySimulator(events)
    torch.manual_seed(42)
    t0 = time.time()
    out_l = leg.simulate(THETA_REF.expand(64, 12), subset="All")
    print(f"legacy simulator: 64 sims x 170 events in {time.time()-t0:.1f}s")
    pred_tot_l, pred_pol_l = out_l["total"].numpy(), out_l["poly"].numpy()

    # --- predictive check figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    scatter_with_ci(axes[0], y_tot, pred_tot, tr_ev,
                    "Fixed simulator at theta_ref -- TOTAL mortality")
    scatter_with_ci(axes[1], y_pol, pred_pol, tr_pol,
                    "Fixed simulator at theta_ref -- SUBNATIONAL mortality")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_sim_predcheck.png", dpi=150)
    plt.close(fig)

    # --- fixed vs legacy figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    med_f = np.median(np.exp(pred_tot) - LOG_OFFSET, axis=0)
    med_l = np.median(np.exp(pred_tot_l) - LOG_OFFSET, axis=0)
    axes[0].plot(pseudo_log(med_l), pseudo_log(med_f), "o", ms=4, alpha=0.6)
    lim = [0, max(pseudo_log(med_f).max(), pseudo_log(med_l).max()) * 1.05]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("legacy median deaths (pseudo-log10)")
    axes[0].set_ylabel("fixed median deaths (pseudo-log10)")
    axes[0].set_title("Per-event predictive medians, fixed vs legacy (same theta)")

    sd_f = pred_tot.std(axis=0)
    sd_l = pred_tot_l.std(axis=0)
    axes[1].plot(sd_l, sd_f, "o", ms=4, alpha=0.6)
    lim = [0, max(sd_f.max(), sd_l.max()) * 1.05]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set_xlabel("legacy sd of log(total+10)")
    axes[1].set_ylabel("fixed sd of log(total+10)")
    axes[1].set_title("Per-event predictive spread, fixed vs legacy")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_sim_fixed_vs_legacy.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / "phase0_sim_metrics.txt", "w") as fh:
        fh.write(f"theta_ref = {THETA_REF.tolist()}\n\n")
        metrics(y_tot, pred_tot, tr_ev, "FIXED / total / train", fh)
        metrics(y_tot, pred_tot, ~tr_ev, "FIXED / total / test", fh)
        metrics(y_pol, pred_pol, tr_pol, "FIXED / subnat / train", fh)
        metrics(y_pol, pred_pol, ~tr_pol, "FIXED / subnat / test", fh)
        metrics(y_tot, pred_tot_l, tr_ev, "LEGACY / total / train", fh)
        metrics(y_pol, pred_pol_l, tr_pol, "LEGACY / subnat / train", fh)
        d = np.median(pred_tot, 0) - np.median(pred_tot_l, 0)
        fh.write(f"median |shift| in log-total between simulators: {np.abs(d).mean():.3f}\n")
    print("saved figures + metrics to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
