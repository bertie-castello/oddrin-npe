"""Phase 0 -- reproduce the baselines from the saved sbi runs.

The original scripts saved posterior + posterior-predictive samples (as
parquet, despite the .pt names) into ODDobjects_feather/.  We re-plot both
baselines and quantify the subnational underprediction that motivates the
project. No re-simulation needed.

Outputs (NPE/outputs/):
    phase0_baseline_total.png      -- obs vs predictive median, total data
    phase0_baseline_subnat.png     -- obs vs predictive median, subnational
    phase0_baseline_posteriors.png -- marginal posteriors, total vs subnat run
    phase0_baseline_metrics.txt    -- underprediction metrics
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from npe_oddrin.config import BASELINE_FILES, OUTPUT_DIR, PARAM_NAMES

N_TRAIN_EVENTS = 113
N_TRAIN_POLY = 576   # verified against local data (Train polygons come first)


def load(name):
    df = pd.read_parquet(BASELINE_FILES[name])
    return np.array(df["tensor"].tolist())


def pseudo_log(x):
    return np.where(x < 1, 0, np.log10(np.maximum(x, 1)))


def scatter_with_ci(ax, y_obs, pred, train_mask, title):
    """y_obs, pred on log(y+10) scale; plot on pseudo-log10 person scale."""
    y_phys = np.exp(y_obs) - 10
    pred_phys = np.exp(pred) - 10
    med = np.median(pred_phys, axis=0)
    lo = np.quantile(pred_phys, 0.05, axis=0)
    hi = np.quantile(pred_phys, 0.95, axis=0)
    for mask, color, label in [(train_mask, "tab:blue", "Train"),
                               (~train_mask, "tab:red", "Test")]:
        ax.errorbar(pseudo_log(y_phys[mask]), pseudo_log(med[mask]),
                    yerr=[np.abs(pseudo_log(med[mask]) - pseudo_log(lo[mask])),
                          np.abs(pseudo_log(hi[mask]) - pseudo_log(med[mask]))],
                    fmt="o", ms=3.5, color=color, ecolor=color, alpha=0.45,
                    capsize=2, lw=0.8, label=label)
    lim = [0, pseudo_log(max(y_phys.max(), med.max())) * 1.05]
    ax.plot(lim, lim, "k--", lw=1, label="Perfect")
    ticks = np.array([0, 10, 100, 1000, 10000, 100000])
    ax.set_xticks(pseudo_log(ticks)); ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_yticks(pseudo_log(ticks)); ax.set_yticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel("Observed mortality"); ax.set_ylabel("Predictive median")
    ax.set_title(title); ax.legend(fontsize=8)


def underprediction_metrics(y_obs, pred, mask, label, fh):
    """y_obs (D,), pred (S, D) on log(y+10) scale."""
    y, p = y_obs[mask], pred[:, mask]
    med = np.median(p, axis=0)
    resid = y - med                     # >0 means underprediction
    q = (p < y[None, :]).mean(axis=0)   # quantile of obs within predictive
    big = y > np.log(100 + 10)          # events/polygons with >100 deaths
    lines = [
        f"--- {label} (n={mask.sum()}) ---",
        f"mean(obs - median_pred) on log(y+10):        {resid.mean():+.3f}",
        f"frac obs above predictive median:            {(resid > 0).mean():.3f}",
        f"frac obs above 95% predictive quantile:      {(q > 0.95).mean():.3f}",
        f"frac obs below 5% predictive quantile:       {(q < 0.05).mean():.3f}",
        f"[y>100] mean(obs - median_pred):              {resid[big].mean():+.3f}" if big.any() else "",
        f"[y>100] frac obs above predictive median:     {(resid[big] > 0).mean():.3f}" if big.any() else "",
        f"90% CI empirical coverage (5-95):             {((q >= 0.05) & (q <= 0.95)).mean():.3f}",
    ]
    txt = "\n".join(l for l in lines if l)
    print(txt); fh.write(txt + "\n\n")


def main():
    y_tot = load("total_y")                 # (170,) log(y+10), author order
    pred_tot = load("total_predictive")     # (1000, 170)
    y_sub = load("subnat_y")                # (1225,)
    pred_sub = load("subnat_predictive")    # (1000, 1225)
    post_tot = load("total_posterior")      # (1000, 12)
    post_sub = load("subnat_posterior")     # (1000, 12)

    train_tot = np.zeros(len(y_tot), bool); train_tot[:N_TRAIN_EVENTS] = True
    train_sub = np.zeros(len(y_sub), bool); train_sub[:N_TRAIN_POLY] = True

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    scatter_with_ci(axes[0], y_tot, pred_tot, train_tot,
                    "Baseline sbi NPE -- TOTAL per-event mortality")
    scatter_with_ci(axes[1], y_sub, pred_sub, train_sub,
                    "Baseline sbi NPE -- SUBNATIONAL (polygon) mortality")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_baseline_total_vs_subnat.png", dpi=150)
    plt.close(fig)

    # posterior marginals
    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for k, ax in enumerate(axes.ravel()):
        ax.hist(post_tot[:, k], bins=40, alpha=0.55, density=True, label="total run")
        ax.hist(post_sub[:, k], bins=40, alpha=0.55, density=True, label="subnat run")
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Baseline posterior marginals: total vs subnational conditioning")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_baseline_posteriors.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / "phase0_baseline_metrics.txt", "w") as fh:
        underprediction_metrics(y_tot, pred_tot, train_tot, "TOTAL / train events", fh)
        underprediction_metrics(y_tot, pred_tot, ~train_tot, "TOTAL / test events", fh)
        underprediction_metrics(y_sub, pred_sub, train_sub, "SUBNAT / train polygons", fh)
        underprediction_metrics(y_sub, pred_sub, ~train_sub, "SUBNAT / test polygons", fh)
        for name, post in [("total", post_tot), ("subnat", post_sub)]:
            fh.write(f"--- posterior means ({name} run) ---\n")
            for k, pn in enumerate(PARAM_NAMES):
                fh.write(f"{pn:22s} {post[:, k].mean():+.3f}  (sd {post[:, k].std():.3f})\n")
            fh.write("\n")

    print("\nSaved figures + metrics to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
