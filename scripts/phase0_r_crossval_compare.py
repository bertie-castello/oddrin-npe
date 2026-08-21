"""Compare the R (DispX) and Python (fixed) simulators at theta_ref.

Reads per-simulation mortality totals written by phase0_r_crossval.R and
simulates the same events with the Python simulator at the same theta.
Comparison on log(y+10): mean, sd, quantiles, KS statistic.

Run AFTER the R script:  .venv/bin/python scripts/phase0_r_crossval_compare.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR, THETA_REF
from npe_oddrin.data import load_events_cached
from npe_oddrin.simulator import MortalitySimulator

R_DIR = OUTPUT_DIR / "r_crossval"
B = 200


def main():
    events = load_events_cached()
    by_name = {e.name: i for i, e in enumerate(events)}
    sim = MortalitySimulator(events)

    files = sorted(R_DIR.glob("*.csv"))
    if not files:
        sys.exit("no R outputs found in " + str(R_DIR))

    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for k, f in enumerate(files):
        name = f.stem.split("_", 1)[1]
        r_mort = pd.read_csv(f)["mort"].to_numpy().astype(np.float64)
        i = by_name[name]
        torch.manual_seed(1234 + i)
        t, _ = sim._simulate_event(i, THETA_REF.expand(B, 12))
        p_mort = t.numpy().astype(np.float64)  # float64: float32 log() offsets
        #   the discrete atoms vs R's float64 log and fabricates KS distance

        r_log = np.log(r_mort + LOG_OFFSET)
        p_log = np.log(p_mort + LOG_OFFSET)
        ks = ks_2samp(r_mort, p_mort)   # KS on raw counts (tie-exact)
        rows.append({
            "event": name,
            "obs": events[i].total_mort,
            "R_median": np.median(r_mort), "Py_median": np.median(p_mort),
            "R_mean_log": r_log.mean(), "Py_mean_log": p_log.mean(),
            "R_sd_log": r_log.std(), "Py_sd_log": p_log.std(),
            "R_q90": np.quantile(r_mort, .9), "Py_q90": np.quantile(p_mort, .9),
            "KS": ks.statistic, "KS_p": ks.pvalue,
        })
        if k < 8:
            ax = axes.ravel()[k]
            bins = np.linspace(min(r_log.min(), p_log.min()),
                               max(r_log.max(), p_log.max()), 30)
            ax.hist(r_log, bins=bins, alpha=0.55, density=True, label="R DispX")
            ax.hist(p_log, bins=bins, alpha=0.55, density=True, label="Python fixed")
            ax.axvline(np.log(events[i].total_mort + LOG_OFFSET), color="k",
                       ls="--", lw=1, label="observed")
            ax.set_title(f"{name}\nKS={ks.statistic:.2f}", fontsize=8)
            if k == 0:
                ax.legend(fontsize=7)
            ax.set_xlabel("log(total deaths + 10)", fontsize=7)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase0_r_crossval_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    fig.suptitle("R (ODDRIN DispX) vs Python (fixed) simulator at theta_ref "
                 f"({B} sims/event)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_r_crossval.png", dpi=140)
    print("saved", OUTPUT_DIR / "phase0_r_crossval.png")


if __name__ == "__main__":
    main()
