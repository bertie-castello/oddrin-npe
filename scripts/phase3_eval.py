"""Phase 3 -- evaluate NPE variants against ABC-SMC on the 57 test events.

ABC-SMC reference: the saved run
abcsmc_start_step_..._Sept25_NormalCDF_ESplus0.1AVE_RFwithTot_range1
(1034 particles x 19 params x 300 steps; last filled step used, importance
weights respected). Mortality-parameter mapping verified against
ODDRIN/RCode/Model.R (mortality = Lambda2; eps order local/hazard_mort/...;
vuln order PDens,SHDI,GNIc,Vs30,EQFreq,FirstHaz,Night,FirstHaz.Night):

    ours   sigma tau  mu  kappa PDens SHDI GNIc Vs30 EQFreq night first n*f
    ABC id   7    6    2    3    11    12   13   14    15     17    16   18

Caveats reported alongside results: ABC-SMC was fitted on all three impact
types jointly (mortality + displacement + building damage) with the R
simulator; predictives here are generated through the *fixed Python
simulator* for every method, so the comparison isolates the posterior.

Metrics on log(y+10): CRPS (per-dim, ensemble form), 90%/95% central-interval
coverage, mean residual for large events, and the simulation budget.

Usage: .venv/bin/python scripts/phase3_eval.py --models npe_subnat npe_contam rnpe
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import (crps_ensemble, pred_plot, randomized_pit,
                     tail_diagnostics)
from npe_oddrin.config import ABCSMC_FILE, LOG_OFFSET, OUTPUT_DIR, PARAM_NAMES
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.robust_sim import (ContaminatedSimulator, MagStudentTSimulator,
                                   MagXSimulator, PooledScaleSimulator,
                                   ReportingErrorSimulator, RobitSimulator,
                                   SkewTSimulator, StudentTSimulator)
from npe_oddrin.simulator import MortalitySimulator

ABC_IDX = [7, 6, 2, 3, 11, 12, 13, 14, 15, 17, 16, 18]


def simulator_registry(events):
    """Each posterior is scored with its OWN error model (reported scale).
    Prefix-matched, most specific first."""
    base = MortalitySimulator(events)
    skt = SkewTSimulator(events)
    stt = StudentTSimulator(events)
    return [
        ("npe_skewt_contam", ContaminatedSimulator(events, base=skt, n_base=14), 16),
        ("npe_skewt", skt, 14),
        ("npe_mrep", ReportingErrorSimulator(events, base=stt, n_base=13), 15),
        ("npe_magx", MagXSimulator(events), 14),
        ("npe_mag", MagStudentTSimulator(events), 14),
        ("npe_robit", RobitSimulator(events), 14),
        ("npe_pool", PooledScaleSimulator(events), 14),
        ("npe_student", stt, 13),
        ("npe_contam", ContaminatedSimulator(events, base=base, n_base=12), 14),
        ("", base, 12),   # default: Gaussian-error simulator
    ]


def pick_sim(registry, name):
    for prefix, sim, dim in registry:
        if name.startswith(prefix):
            return sim, dim
    raise KeyError(name)


def load_abcsmc_posterior(n=1000, seed=0):
    import rdata
    conv = rdata.conversion.convert(rdata.parser.parse_file(str(ABCSMC_FILE)))
    ess = conv["essstore"]
    last = int(np.where(~np.isnan(ess))[0].max())
    om = conv["Omega_sample_phys"][:, :, last]     # (1034, 19)
    w = conv["W"][:, last]
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(w), size=n, replace=True, p=w)
    theta = om[idx][:, ABC_IDX]
    meta = {"step": last, "ess": float(1 / np.sum(w ** 2)),
            "n_steps_run": int((~np.isnan(ess)).sum())}
    return torch.tensor(theta, dtype=torch.float32), meta


def eval_predictive(y, pred, mask):
    """y (D,), pred (S,D) log scale; returns dict of scalar metrics."""
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > np.log(100 + LOG_OFFSET)
    out = {
        "crps": crps_ensemble(yv, p).mean(),
        "cov90": ((q >= 0.05) & (q <= 0.95)).mean(),
        "cov95": ((q >= 0.025) & (q <= 0.975)).mean(),
        "resid_mean": (yv - med).mean(),
    }
    out.update(tail_diagnostics(yv, p))
    if big.any():
        # Historical outcome-selected diagnostic; its null expectation is
        # positive even under correct specification.
        out["resid_big"] = (yv - med)[big].mean()
        out["frac_above_big"] = ((yv - med) > 0)[big].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["npe_subnat"],
                    help="names whose phase2_<name>_posterior.parquet exists")
    ap.add_argument("--n-pred", type=int, default=1000)
    args = ap.parse_args()

    events = load_events_cached()
    sim = MortalitySimulator(events)
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    test_ev, test_poly = ~train_ev.numpy(), ~train_poly.numpy()

    posteriors = {}
    theta_abc, abc_meta = load_abcsmc_posterior(args.n_pred)
    posteriors["ABC-SMC"] = theta_abc
    print(f"ABC-SMC: step {abc_meta['step']}, ess {abc_meta['ess']:.0f}")

    for name in args.models:
        f = OUTPUT_DIR / f"phase2_{name}_posterior.parquet"
        if not f.exists():
            print(f"! missing {f}, skipping {name}")
            continue
        arr = np.array(pd.read_parquet(f)["tensor"].tolist(), dtype=np.float32)
        posteriors[name] = torch.tensor(arr)           # full parameter vector

    registry = simulator_registry(events)
    results = {}
    rows = []
    for name, theta in posteriors.items():
        own_sim, dim = pick_sim(registry, name)
        torch.manual_seed(99)
        pred = own_sim.simulate(theta[: args.n_pred, :dim], subset="All")
        pt, pp = pred["total"].numpy(), pred["poly"].numpy()
        results[name] = (pt, pp)
        r_ev = eval_predictive(log_total.numpy(), pt, test_ev)
        r_pl = eval_predictive(log_poly.numpy(), pp, test_poly)
        rows.append({"model": name,
                     **{f"ev_{k}": v for k, v in r_ev.items()},
                     **{f"poly_{k}": v for k, v in r_pl.items()}})
        print(name, "test-event CRPS %.4f cov90 %.2f | test-poly CRPS %.4f "
              "cov90 %.2f resid_big %+0.2f"
              % (r_ev["crps"], r_ev["cov90"], r_pl["crps"], r_pl["cov90"],
                 r_pl.get("resid_big", float("nan"))))

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "phase3_metrics.csv", index=False)

    # predictive scatter grid
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(13, 5.5 * n), squeeze=False)
    for i, (name, (pt, pp)) in enumerate(results.items()):
        pred_plot(axes[i, 0], log_total.numpy(), pt, train_ev.numpy(),
                  f"{name} -- TOTAL")
        pred_plot(axes[i, 1], log_poly.numpy(), pp, train_poly.numpy(),
                  f"{name} -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase3_predchecks.png", dpi=140)
    plt.close(fig)

    # posterior marginal comparison
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for k, ax in enumerate(axes.ravel()):
        for name, theta in posteriors.items():
            ax.hist(theta[:, k].numpy(), bins=40, density=True, alpha=0.45,
                    label=name)
        ax.set_title(PARAM_NAMES[k], fontsize=9)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Posterior marginals: ABC-SMC vs NPE variants (mortality params)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase3_posteriors.png", dpi=140)
    plt.close(fig)

    with open(OUTPUT_DIR / "phase3_summary.txt", "w") as fh:
        fh.write(f"ABC-SMC: {abc_meta}\n")
        fh.write("ABC-SMC budget: >= 1034 particles x 253 steps x Npart sims "
                 "~ O(2.5e6) simulations (thesis figure)\n")
        fh.write("NPE budget: simulation bank size (see cache/simbank) "
                 "+ ~0 per additional conditioning\n\n")
        fh.write(df.to_string(index=False))
        fh.write("\n\nCaveat: ABC-SMC posterior conditioned on mortality + "
                 "displacement + building damage jointly and on the R "
                 "simulator; NPE variants condition on mortality only. All "
                 "predictives above use the fixed Python simulator.\n")
    print("saved phase3 outputs")


if __name__ == "__main__":
    main()
