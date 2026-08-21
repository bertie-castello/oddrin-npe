"""Print every scored Phase 4 model side by side -- one command, no file digging.

Reads whatever phase4_eval.py has already written (outputs/phase4_*_metrics_*.csv
and the posterior parquets), so run phase4_eval.py per model first.

    python scripts/phase4_table.py                 # everything found
    python scripts/phase4_table.py --impact all    # + the per-impact table
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from npe_oddrin.config import MULTI_T_PARAM_NAMES, OUTPUT_DIR

# published univariate/ABC reference rows (PHASE_LOG Phase 3 final table)
REFERENCE = [
    ("ABC-SMC (~2.5e6 sims)", 0.3153, 0.860, 1.62, 0.0585, 0.934, 1.86),
    ("npe_subnat (61k, mort-only)", 0.3404, 0.877, 1.20, 0.0594, 0.928, 1.62),
    ("npe_student (61k, mort-only)", 0.3153, 0.860, 1.02, 0.0573, 0.931, 1.29),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impact", choices=["none", "all"], default="none")
    args = ap.parse_args()

    rows = []
    for f in sorted(OUTPUT_DIR.glob("phase4_*_metrics_mortality.csv")):
        name = f.name[len("phase4_"):-len("_metrics_mortality.csv")]
        d = pd.read_csv(f)
        r = d[d.model == name]
        if not len(r):
            continue
        r = r.iloc[0]
        rows.append((name, r.ev_crps, r.ev_cov90, r.ev_resid_big,
                     r.poly_crps, r.poly_cov90, r.poly_resid_big))

    print("\nMORTALITY on the test set (phase3 masks -- comparable to the "
          "univariate table)\n")
    hdr = (f"{'model':32s} {'ev CRPS':>8s} {'ev cov90':>9s} {'ev big':>8s}"
           f" {'poly CRPS':>10s} {'poly cov90':>11s} {'poly big':>9s}")
    print(hdr); print("-" * len(hdr))
    for n, a, b, c, d_, e, f_ in REFERENCE:
        print(f"{n:32s} {a:8.4f} {b:9.3f} {c:+8.2f} {d_:10.4f} {e:11.3f} {f_:+9.2f}")
    print("-" * len(hdr))
    for n, a, b, c, d_, e, f_ in rows:
        print(f"{n:32s} {a:8.4f} {b:9.3f} {c:+8.2f} {d_:10.4f} {e:11.3f} {f_:+9.2f}")

    # rho and the other joint parameters
    print("\nJOINT PARAMETERS (posterior mean +- sd; ABC-SMC rho = 0.644 +- 0.184,"
          "\nand the model-free residual diagnostic also says rho ~ 0.644)\n")
    keys = ["rho", "sigma_disp", "sigma_bd", "mu_disp", "mu_bd", "nu",
            "sigma", "tau", "mu", "kappa"]
    idx = {k: MULTI_T_PARAM_NAMES.index(k) for k in keys}
    print(f"{'model':32s} " + " ".join(f"{k:>13s}" for k in keys))
    for f in sorted(OUTPUT_DIR.glob("phase4_*_posterior.parquet")):
        name = f.name[len("phase4_"):-len("_posterior.parquet")]
        a = np.array(pd.read_parquet(f)["tensor"].tolist(), dtype=np.float32)
        line = f"{name:32s} "
        for k in keys:
            i = idx[k]
            line += (f"{a[:, i].mean():+6.2f}+-{a[:, i].std():4.2f} "
                     if i < a.shape[1] else f"{'-':>13s} ")
        print(line)

    if args.impact == "all":
        print("\nALL IMPACTS (usable test columns)\n")
        parts = []
        for f in sorted(OUTPUT_DIR.glob("phase4_*_metrics_byimpact.csv")):
            name = f.name[len("phase4_"):-len("_metrics_byimpact.csv")]
            d = pd.read_csv(f)
            parts.append(d[d.model == name])
        if parts:
            d = pd.concat(parts)
            print(d[["model", "impact", "level", "n", "crps", "cov90",
                     "resid_mean", "resid_big", "frac_above_big"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()


if __name__ == "__main__":
    main()
