"""Shared plotting/metrics helpers for the phase scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) # import from the repo root

import matplotlib
matplotlib.use("Agg") # draw straight to raster (no X11) 
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

# (no qual assurance for module level import not at top)

from npe_oddrin.config import LOG_OFFSET

def pseudo_log(x):
    return np.where(x < 1, 0, np.log10(np.maximum(x, 1)))


def pred_plot(ax, y_obs_log, pred_log, train_mask, title):
    """Observed vs predictive-median scatter with 90% bands, pseudo-log scale."""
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
    ax.plot([0, 5.2], [0, 5.2], "k--", lw=1)
    ticks = np.array([0, 10, 100, 1000, 10000, 100000])
    ax.set_xticks(pseudo_log(ticks))
    ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=8)
    ax.set_yticks(pseudo_log(ticks))
    ax.set_yticklabels([f"{t:,}" for t in ticks], fontsize=8)
    ax.set_xlabel("Observed mortality")
    ax.set_ylabel("Predictive median")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


def randomized_pit(y, pred, seed=0):
    """PIT with randomised ties on the (discrete) count scale:
    q = P(sim < y) + U * P(sim = y). y (D,), pred (S, D) on log(y+10)."""
    rng = np.random.default_rng(seed)
    yc = np.round(np.exp(y) - LOG_OFFSET)
    pc = np.round(np.exp(pred) - LOG_OFFSET)
    lo = (pc < yc[None, :]).mean(axis=0)
    eq = (pc == yc[None, :]).mean(axis=0)
    return lo + rng.uniform(size=len(yc)) * eq


def metrics_block(y, pred, mask, label, fh):
    """Underprediction/coverage metrics on the log(y+10) scale.
    Coverage uses randomised-tie PIT (zero counts would otherwise always
    fall 'below the 5% quantile' and wreck the number)."""
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    resid = yv - med
    q = randomized_pit(yv, p)
    big = yv > np.log(100 + LOG_OFFSET)
    tail = tail_diagnostics(yv, p)
    lines = [
        f"--- {label} (n={mask.sum()}) ---",
        f"mean(obs - median_pred):            {resid.mean():+.3f}",
        f"frac obs > predictive median:       {(resid > 0).mean():.3f}",
        f"90% band coverage:                  {((q >= 0.05) & (q <= 0.95)).mean():.3f}",
        # Retain the historical number for comparison, but label the selection
        # explicitly.  Conditioning on realised y > 100 makes its null mean
        # positive even for a perfectly specified model; it is not a bias
        # estimate and must not be read against zero.
        (f"[observed y>100; outcome-selected] mean resid: "
         f"{resid[big].mean():+.3f}; frac above med: "
         f"{(resid[big] > 0).mean():.3f}" if big.any() else ""),
        f"proper upper-tail twCRPS@100:          {tail['twcrps100']:.4f}",
        (f"[top 10% predictive risk, n={tail['risk10_n']}] mean resid: "
         f"{tail['risk10_resid']:+.3f}; mean randomized PIT: "
         f"{tail['risk10_pit_mean']:.3f}"),
    ]
    txt = "\n".join(l for l in lines if l)
    print(txt)
    fh.write(txt + "\n\n")


def crps_ensemble(y, pred):
    """CRPS per dimension from an ensemble (S, D) vs obs (D,): energy form.
    CRPS = E|X - y| - 0.5 E|X - X'|."""
    S = pred.shape[0]
    t1 = np.abs(pred - y[None, :]).mean(axis=0)
    ps = np.sort(pred, axis=0)
    # E|X - X'| = 2/S^2 * sum_i (2i - S + 1... ) use pairwise via sorted form:
    w = (2 * np.arange(1, S + 1) - S - 1)[:, None]
    t2 = (w * ps).sum(axis=0) * 2 / (S * S)
    return t1 - 0.5 * t2


def threshold_weighted_crps(y, pred, threshold_count=100):
    """Proper upper-tail-weighted CRPS via a chaining transformation.

    For weight w(z) = 1[z >= u], the threshold-weighted CRPS is ordinary
    CRPS after v(z) = max(z-u, 0).  Inputs use the project's log(y+10)
    convention, so ``u = log(threshold_count + LOG_OFFSET)``.  Unlike taking
    a residual only where the realised observation exceeds the threshold,
    this remains a proper score and has no outcome-selection bias.
    """
    u = np.log(float(threshold_count) + LOG_OFFSET)
    return crps_ensemble(np.maximum(y - u, 0.0),
                         np.maximum(pred - u, 0.0))


def tail_diagnostics(y, pred, *, risk_fraction=0.10, seed=0):
    """Proper/ex-ante tail diagnostics for one already-selected data split.

    The risk stratum is chosen from the forecast median only, never from the
    realised outcome.  Under conditional calibration its randomized PITs are
    uniform even after this selection.  The historical ``y > 100`` residual
    can still be reported separately as a descriptive statistic, but it must
    be calibrated against a simulated selected-null rather than against zero.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    if y.ndim != 1 or pred.ndim != 2 or pred.shape[1] != y.shape[0]:
        raise ValueError("expected y (D,) and pred (S,D)")
    k = max(1, int(np.ceil(risk_fraction * y.size)))
    risk = np.median(pred, axis=0)
    idx = np.argpartition(risk, -k)[-k:]
    pit = randomized_pit(y[idx], pred[:, idx], seed=seed)
    resid = y[idx] - np.median(pred[:, idx], axis=0)
    return {
        "twcrps100": float(threshold_weighted_crps(y, pred, 100).mean()),
        "risk10_n": int(k),
        "risk10_resid": float(resid.mean()),
        "risk10_pit_mean": float(pit.mean()),
        "risk10_pit_gt95": float((pit > 0.95).mean()),
    }
