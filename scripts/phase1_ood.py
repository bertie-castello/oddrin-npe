"""Phase 1 -- out-of-distribution diagnostics for the real observations.

For every observation dimension (per-polygon and per-event-total mortality),
compute the quantile of the observed value within the *prior-predictive*
distribution (the distribution NPE trains on). Dimensions where the
observation sits above essentially every simulation (q ~ 1) are the
misspecification carriers; hypothesis: nonzero observed mortality in polygons
with low exposure/intensity, which the simulator cannot reproduce.

Outputs:
    outputs/phase1_ood_quantiles.png
    outputs/phase1_ood_table.csv        -- every polygon with flags + features
    outputs/phase1_ood_summary.txt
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

from npe_oddrin import simbank
from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.summaries import POLY_FEATURE_NAMES, all_polygon_features

N_SIMS = 4096


def quantiles_with_ties(sim, obs):
    """q_lo = P(sim < obs), q_hi = P(sim <= obs) per dimension."""
    lo = (sim < obs[None, :]).float().mean(0)
    hi = (sim <= obs[None, :]).float().mean(0)
    return lo.numpy(), hi.numpy()


def main():
    events = load_events_cached()
    bank = simbank.load(N_SIMS)
    print(f"bank: {bank['poly'].shape[0]} sims")

    log_total, log_poly, poly_ev, poly_empty, train_ev, train_poly = observed_vectors(events)

    q_lo_p, q_hi_p = quantiles_with_ties(bank["poly"], log_poly)
    q_lo_t, q_hi_t = quantiles_with_ties(bank["total"], log_total)

    # --- conditional (theta_ref) predictive: the sharp misspecification probe ---
    from npe_oddrin.config import THETA_REF
    from npe_oddrin.simulator import MortalitySimulator
    ref_cache = OUTPUT_DIR.parent / "cache" / "theta_ref_ensemble.pt"
    if ref_cache.exists():
        ref = torch.load(ref_cache, weights_only=True)
    else:
        sim = MortalitySimulator(events)
        torch.manual_seed(7)
        chunks = [sim.simulate(THETA_REF.expand(256, 12), subset="All")
                  for _ in range(8)]
        ref = {"total": torch.cat([c["total"] for c in chunks]),
               "poly": torch.cat([c["poly"] for c in chunks])}
        torch.save(ref, ref_cache)
    r_lo_p, r_hi_p = quantiles_with_ties(ref["poly"], log_poly)
    r_lo_t, r_hi_t = quantiles_with_ties(ref["total"], log_total)

    feats = all_polygon_features(events).numpy()
    obs_deaths = (np.exp(log_poly.numpy()) - LOG_OFFSET).round().astype(int)

    ev_names = [e.name for e in events]
    df = pd.DataFrame(feats, columns=POLY_FEATURE_NAMES)
    df.insert(0, "event", [ev_names[i] for i in poly_ev])
    df.insert(1, "flag", np.where(train_poly.numpy(), "Train", "Test"))
    df["observed"] = obs_deaths
    df["q_lo"] = q_lo_p
    df["q_hi"] = q_hi_p
    df["sim_max"] = bank["poly"].max(0).values.numpy()          # log scale
    df["ood_high"] = q_lo_p > 0.995     # obs above >99.5% of prior predictive
    df["ood_low"] = q_hi_p < 0.005
    df["above_all_sims"] = log_poly.numpy() > df["sim_max"].values + 1e-6
    df["q_ref_lo"] = r_lo_p
    df["q_ref_hi"] = r_hi_p
    df["ref_ood_high"] = r_lo_p > 0.995
    df["ref_ood_low"] = r_hi_p < 0.005
    df.to_csv(OUTPUT_DIR / "phase1_ood_table.csv", index=False)

    with open(OUTPUT_DIR / "phase1_ood_summary.txt", "w") as fh:
        def w(s=""):
            print(s); fh.write(s + "\n")

        nz = obs_deaths > 0
        w(f"polygons: {len(df)}  (nonzero observed: {nz.sum()})")
        w(f"OOD-high polygons (q_lo>0.995): {df.ood_high.sum()} "
          f"({df.ood_high.mean()*100:.1f}%)")
        w(f"  of which observed above ALL {N_SIMS} sims: {df.above_all_sims.sum()}")
        w(f"OOD-low polygons (q_hi<0.005): {df.ood_low.sum()}")
        w("")
        w("OOD-high rate by max-MMI bin (nonzero-observed polygons only):")
        bins = [0, 5, 6, 7, 8, 10]
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = nz & (df.max_mmi >= lo) & (df.max_mmi < hi)
            if m.sum():
                w(f"  MMI [{lo},{hi}): n={m.sum():4d}  OOD-high {df.ood_high[m].mean()*100:5.1f}%")
        w("")
        w("OOD-high rate by log10 exposed population (nonzero-observed only):")
        lp = df.log_pop_total / np.log(10)
        for lo, hi in [(0, 3), (3, 4), (4, 5), (5, 6), (6, 9)]:
            m = nz & (lp >= lo) & (lp < hi)
            if m.sum():
                w(f"  pop 1e{lo}-1e{hi}: n={m.sum():4d}  OOD-high {df.ood_high[m].mean()*100:5.1f}%")
        w("")
        top = df[df.ood_high].sort_values("q_lo", ascending=False)
        w(f"top OOD-high polygons (obs deaths, max MMI, pop, event):")
        for _, r in top.head(25).iterrows():
            w(f"  {r.event:24s} {r.flag:5s} obs={r.observed:7d} maxMMI={r.max_mmi:4.1f} "
              f"pop={np.expm1(r.log_pop_total):>10.0f} q_lo={r.q_lo:.4f}")
        w("")
        # events (totals)
        ood_t = q_lo_t > 0.995
        w(f"event totals OOD-high vs PRIOR predictive: {ood_t.sum()}/{len(ood_t)}")
        for i in np.where(ood_t)[0]:
            w(f"  {ev_names[i]:24s} obs={int(np.exp(log_total[i])-LOG_OFFSET):7d} q_lo={q_lo_t[i]:.4f}")

        w("")
        w("==== conditional predictive at theta_ref (2048 sims) ====")
        w(f"polygons OOD-high (q_ref_lo>0.995): {df.ref_ood_high.sum()} "
          f"({df.ref_ood_high.mean()*100:.1f}%)   OOD-low: {df.ref_ood_low.sum()}")
        w("OOD-high rate by max-MMI bin (nonzero-observed polygons):")
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = nz & (df.max_mmi >= lo) & (df.max_mmi < hi)
            if m.sum():
                w(f"  MMI [{lo},{hi}): n={m.sum():4d}  OOD-high {df.ref_ood_high[m].mean()*100:5.1f}%")
        w("zero-observed polygons OOD-low rate (model insists on deaths): "
          f"{df.ref_ood_low[~nz].mean()*100:.1f}%")
        top = df[df.ref_ood_high].sort_values("observed", ascending=False)
        w("top theta_ref OOD-high polygons:")
        for _, r in top.head(25).iterrows():
            w(f"  {r.event:24s} {r.flag:5s} obs={r.observed:7d} maxMMI={r.max_mmi:4.1f} "
              f"pop={np.expm1(r.log_pop_total):>10.0f} q_ref_lo={r.q_ref_lo:.4f}")
        rt = r_lo_t > 0.995
        w(f"event totals OOD-high vs theta_ref predictive: {rt.sum()}/{len(rt)}")
        for i in np.where(rt)[0]:
            w(f"  {ev_names[i]:24s} obs={int(np.exp(log_total[i])-LOG_OFFSET):7d} q_ref_lo={r_lo_t[i]:.4f}")

    # ---- figure ----
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    nzm = obs_deaths > 0

    ax = axes[0, 0]
    ax.hist(q_lo_p[~poly_empty.numpy()], bins=50, color="tab:blue", alpha=0.8)
    ax.set_title("PRIOR-predictive quantile (polygons, non-empty)")
    ax.set_xlabel("q_lo = P(sim < obs)"); ax.set_ylabel("count")

    ax = axes[1, 0]
    ax.hist(r_lo_p[~poly_empty.numpy()], bins=50, color="tab:purple", alpha=0.8)
    ax.set_title("theta_ref-predictive quantile (polygons, non-empty)")
    ax.set_xlabel("q_ref_lo"); ax.set_ylabel("count")

    ax = axes[0, 1]
    sc = ax.scatter(df.max_mmi[nzm], np.log10(np.maximum(obs_deaths[nzm], 1)),
                    c=r_lo_p[nzm], cmap="coolwarm", s=14, vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="q_ref_lo")
    ax.set_xlabel("polygon max MMI"); ax.set_ylabel("log10 observed deaths")
    ax.set_title("Nonzero polygons: theta_ref OOD (red) vs intensity")

    ax = axes[1, 1]
    ax.scatter(df.log_pop_total[nzm] / np.log(10),
               np.log10(np.maximum(obs_deaths[nzm], 1)),
               c=r_lo_p[nzm], cmap="coolwarm", s=14, vmin=0, vmax=1)
    ax.set_xlabel("log10 exposed population in polygon")
    ax.set_ylabel("log10 observed deaths")
    ax.set_title("Nonzero polygons: theta_ref OOD vs exposure")

    ax = axes[0, 2]
    ax.hist(q_lo_t, bins=40, color="tab:green", alpha=0.8)
    ax.set_title("PRIOR-predictive quantile (event totals)")
    ax.set_xlabel("q_lo"); ax.set_ylabel("count")

    ax = axes[1, 2]
    ax.hist(r_lo_t, bins=40, color="tab:olive", alpha=0.8)
    ax.set_title("theta_ref-predictive quantile (event totals)")
    ax.set_xlabel("q_ref_lo"); ax.set_ylabel("count")

    fig.suptitle("Phase 1: OOD diagnostics against the prior predictive "
                 f"({N_SIMS} sims, fixed simulator)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase1_ood_quantiles.png", dpi=150)
    print("saved", OUTPUT_DIR / "phase1_ood_quantiles.png")


if __name__ == "__main__":
    main()
