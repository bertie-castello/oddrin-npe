"""Phase 5 -- one command that pulls EVERY model in the project and scores them
against each other on identical footing.

Discovers posteriors by globbing outputs/phase{2,4,5}_*_posterior.parquet, adds
the ABC-SMC reference, pushes each through ITS OWN error model, and scores all
of them on the Phase-3 test masks (57 test events; all their polygons). Nothing
is copied from a previous run's numbers -- every row is recomputed here with the
same seed, the same predictive sample size and the same metric code, so rows are
comparable by construction.

Outputs (all in outputs/):
    phase5_comparison.csv           every metric, every model
    phase5_comparison.md            the table, ready to paste into the write-up
    phase5_comparison.txt           same plus provenance and caveats
    phase5_frontier.png             the bias<->sharpness frontier, by family
    phase5_pit.png                  rank histograms for the leading models
    phase5_posteriors.png           mortality-parameter marginals vs ABC-SMC
    phase5_budget.png               CRPS against simulation budget

Usage:
    python scripts/phase5_compare.py                     # everything found
    python scripts/phase5_compare.py --models npe_student npe_pp npe_mmdpb
    python scripts/phase5_compare.py --top 8 --no-abc
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import crps_ensemble, randomized_pit, tail_diagnostics
from npe_oddrin.config import (CACHE_DIR, LOG_OFFSET, MULTI_PARAM_NAMES,
                               MULTI_T_PARAM_NAMES, N_PARAMS_MULTI,
                               N_PARAMS_MULTI_T, OUTPUT_DIR, PARAM_NAMES)
from npe_oddrin.data import (load_events_cached, load_multi_impacts_cached,
                             multi_event_totals, multi_observed_vectors,
                             observed_vectors)
from npe_oddrin.robust_sim import (ContaminatedSimulator, MagStudentTSimulator,
                                   MagXSimulator, PooledScaleSimulator,
                                   ReportingErrorSimulator, RobitSimulator,
                                   SkewTSimulator, StudentTSimulator)
from npe_oddrin.latentpoly import (LatentPolySimulator,
                                   LatentPolyStudentTSimulator)
from npe_oddrin.polyerr import PolygonReportingErrorSimulator
from npe_oddrin.simulator import MortalitySimulator
from npe_oddrin.twoscale import (RHO_SHORT, TwoScaleSimulator,
                                 TwoScaleStudentTSimulator)
from phase3_eval import load_abcsmc_posterior

# ABC-SMC budget, from the thesis (1034 particles x ~253 accepted SMC steps)
ABC_BUDGET = 2_500_000

# family -> which methodological question a row answers. Drives the frontier
# plot's colouring and the grouping in the markdown table.
FAMILY_RULES = [
    (r"^ABC-SMC", "reference (ABC-SMC)"),
    (r"^npe_(renyi|renyit)", "Renyi NPE (fitting divergence)"),
    (r"^npe_pp", "power posterior (likelihood tempering)"),
    (r"^npe_mmdpb", "MMD posterior bootstrap"),
    (r"^npe_ace", "amortised cost estimation v2"),
    (r"^npe_twoscale", "two-scale field (Phase 7)"),
    (r"^npe_latentpoly", "polygon random effect (Phase 10)"),
    (r"^npe_polyerr", "polygon reporting error (Phase 9)"),
    (r"^npe_magrho", "magnitude-scaled range (Phase 7b)"),
    (r"^npe_rho\d{4}", "GRF range profile (Phase 7b)"),
    (r"^npe_(gbi|mmd|srflow)", "GBI v1 (scoring-rule targets)"),
    (r"^rnpe", "RNPE denoising"),
    (r"^npe_multi", "multivariate (19/20 param)"),
    (r"^npe_(student|skewt|contam|mrep|robit|pool|mag|magx)", "error-model NPE"),
    (r"^npe_(subnat|total)", "baseline NPE"),
]

# Simulation budgets not recoverable from a checkpoint. The GBI v1 family costs
# TWO draws per bank theta (the pair bank is what makes the cost label
# unbiased), hence 2 x 61,440; npe_srflow reuses that same cost network.
# `rnpe` is deliberately absent: it is being re-run at a larger budget (see
# PHASE_LOG "BUG (2026-08-10)"), so it reads its size from the summary-NPE
# checkpoint that produced the posterior instead of from a number here that
# would go stale the moment the row is replaced.
KNOWN_BUDGETS = {
    "npe_subnat": 61440, "npe_total": 61440,
    "npe_gbi": 122880, "npe_gbiw": 122880,
    "npe_mmd": 122880, "npe_mmdw": 122880, "npe_srflow": 122880,
    "rnpe_multi": 61440, "rnpe_multi_t": 61440,
}


def family_of(name):
    for pat, fam in FAMILY_RULES:
        if re.match(pat, name):
            return fam
    return "other"


def simulator_registry(events):
    """Each posterior scored with its OWN error model. Prefix-matched, most
    specific first. Extends phase3_eval's registry with the Phase 5 names --
    every Phase 5 method that trains on the `t` bank carries `t` in its stem."""
    base = MortalitySimulator(events)
    skt = SkewTSimulator(events)
    stt = StudentTSimulator(events)
    return [
        # Phase 7: two-scale field. The `_t` row must precede the plain one --
        # prefix matching is first-hit. A non-default short range is carried in
        # the model NAME (npe_twoscale_r0050) and handled by twoscale_sim,
        # which runs before this registry.
        ("npe_twoscale_t", TwoScaleStudentTSimulator(events), 14),
        ("npe_twoscale", TwoScaleSimulator(events), 13),
        # Phase 9: per-polygon multiplicative reporting error (13 params).
        ("npe_polyerr", PolygonReportingErrorSimulator(events), 13),
        # Phase 10: additive polygon random effect on latent damage. `_t` first
        # -- prefix matching is first-hit, and the 14-param Student-t rung must
        # not fall through to the 13-param Gaussian entry.
        ("npe_latentpoly_t", LatentPolyStudentTSimulator(events), 14),
        ("npe_latentpoly", LatentPolySimulator(events), 13),
        # Phase 5 variants trained on the Student-t bank
        ("npe_renyit", stt, 13),
        ("npe_ppt", stt, 13),
        # Phase 5 defaults: base Gaussian simulator, 12 params
        ("npe_renyi", base, 12),
        ("npe_pp", base, 12),
        ("npe_mmdpb", base, 12),
        ("npe_ace", base, 12),
        # Phase 2/3 registry, unchanged
        ("npe_skewt_contam", ContaminatedSimulator(events, base=skt, n_base=14), 16),
        ("npe_skewt", skt, 14),
        ("npe_mrep", ReportingErrorSimulator(events, base=stt, n_base=13), 15),
        ("npe_magx", MagXSimulator(events), 14),
        ("npe_mag", MagStudentTSimulator(events), 14),
        ("npe_robit", RobitSimulator(events), 14),
        ("npe_pool", PooledScaleSimulator(events), 14),
        ("npe_student", stt, 13),
        ("npe_contam", ContaminatedSimulator(events, base=base, n_base=12), 14),
        ("", base, 12),
    ]


_TWOSCALE_CACHE = {}
_RHO_CACHE = {}


def rho_ladder_sim(name, events):
    """(sim, dim) for a Phase 7b range-profile model, e.g. `npe_rho0150_t`.

    Each rung is fitted at its OWN fixed rho, so it must be scored through a
    simulator at that rho; the default prefix match would push every rung
    through rho = 1 and misstate its predictive. Returns None otherwise.
    """
    from npe_oddrin.rhoprofile import parse_model_name
    from npe_oddrin.twoscale import (MagRangeSimulator,
                                     MagRangeStudentTSimulator)
    hit = parse_model_name(name)
    if hit is None:
        return None
    rho, variant, _seed, beta = hit
    key = (rho, variant, beta)
    if key not in _RHO_CACHE:
        cls = {"base": MortalitySimulator, "t": StudentTSimulator,
               "magrho": MagRangeSimulator,
               "magrho_t": MagRangeStudentTSimulator}[variant]
        kw = {"rho": rho} if beta is None else {"rho": rho, "beta": beta}
        _RHO_CACHE[key] = (cls(events, **kw),
                           13 if variant.endswith("_t") or variant == "t" else 12)
    return _RHO_CACHE[key]


def twoscale_sim(name, events):
    """(sim, dim) for a Phase 7 model whose name encodes a non-default short
    range, e.g. `npe_twoscale_r0050` -> rho_short = 0.050 deg.

    Scoring a rho_short = 0.05 posterior through the default 0.15 simulator
    would silently mis-state its predictive, which is the kind of error a
    prefix-matched registry invites -- so the range is parsed, not assumed.
    Returns None for every non-Phase-7 name.
    """
    m = re.match(r"^npe_twoscale(_t)?(?:_r(\d{4}))?$", name)
    if m is None:
        return None
    is_t, rho = bool(m.group(1)), RHO_SHORT
    if m.group(2):
        rho = int(m.group(2)) / 1000.0
    key = (is_t, rho)
    if key not in _TWOSCALE_CACHE:
        cls = TwoScaleStudentTSimulator if is_t else TwoScaleSimulator
        _TWOSCALE_CACHE[key] = (cls(events, rho_short=rho), 14 if is_t else 13)
    return _TWOSCALE_CACHE[key]


def tauwide_sim(name, events):
    """(sim, dim) for a Phase 8 wide-tau-prior model, e.g. `npe_tauhi40_t`.

    The SIMULATOR is unaffected by tau's prior bound -- tau is only a scale on
    the local field -- but the parameter count is not, so the Student-t rungs
    must not fall through to the 12-parameter Gaussian entry. Returns None for
    every non-Phase-8 name.
    """
    from npe_oddrin.tauwide import parse_model_name
    hit = parse_model_name(name)
    if hit is None:
        return None
    _tau_hi, variant, _seed = hit
    return ((StudentTSimulator(events), 13) if variant == "t"
            else (MortalitySimulator(events), 12))


def pick_sim(registry, name, events=None):
    if events is not None:
        for resolver in (rho_ladder_sim, twoscale_sim, tauwide_sim):
            hit = resolver(name, events)
            if hit is not None:
                return hit
    for prefix, sim, dim in registry:
        if name.startswith(prefix):
            return sim, dim
    raise KeyError(name)


def budget_of(name):
    """Simulations used, from the checkpoint metadata where available."""
    if name in KNOWN_BUDGETS:
        return KNOWN_BUDGETS[name]
    # `npe_{name}_summary` is the RNPE family: the checkpoint is named after
    # the stage, not the row, so the plain stems below never find it.
    for stem in (name, f"ace_{name}", name.replace("npe_", ""),
                 f"npe_{name}_summary"):
        f = CACHE_DIR / f"{stem}.pt"
        if not f.exists():
            continue
        try:
            ck = torch.load(f, weights_only=False)
        except Exception:
            continue
        meta = ck.get("meta", {}) if isinstance(ck, dict) else {}
        for key in ("n_sims", "n_bank"):
            if meta.get(key):
                return int(meta[key])
    return np.nan


def eval_predictive(y, pred, mask):
    yv, p = y[mask], pred[:, mask]
    med = np.median(p, axis=0)
    q = randomized_pit(yv, p)
    big = yv > np.log(100 + LOG_OFFSET)
    out = {"crps": float(crps_ensemble(yv, p).mean()),
           "cov50": float(((q >= 0.25) & (q <= 0.75)).mean()),
           "cov90": float(((q >= 0.05) & (q <= 0.95)).mean()),
           "cov95": float(((q >= 0.025) & (q <= 0.975)).mean()),
           "resid_mean": float((yv - med).mean())}
    out.update(tail_diagnostics(yv, p))
    if big.any():
        # Outcome-selected and descriptive only.  twcrps100 and risk10_* are
        # the valid proper/ex-ante tail diagnostics for model comparison.
        out["resid_big"] = float((yv - med)[big].mean())
        out["frac_above_big"] = float(((yv - med) > 0)[big].mean())
    return out, q


def discover(patterns, only=None):
    """-> {display name: (path, phase)}, later phases winning name clashes."""
    found = {}
    # Phase 6 is still NOT discovered, despite _phase5.finalize's docstring
    # claiming it is: `npe_contamx` (16 params) and rnpe's `*_nonrobust` rows
    # have no registry entry, so they would fall through to the plain 12-param
    # Gaussian simulator and be scored through the wrong error model. Add the
    # entries to simulator_registry before adding "6" here.
    for phase in ("2", "4", "5", "7", "8", "9", "10"):
        for f in sorted(OUTPUT_DIR.glob(f"phase{phase}_*_posterior.parquet")):
            name = f.name[len(f"phase{phase}_"):-len("_posterior.parquet")]
            if only and name not in only:
                continue
            if patterns and not any(re.search(p, name) for p in patterns):
                continue
            found[name] = (f, phase)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None,
                    help="exact model names; default = everything discovered")
    ap.add_argument("--match", nargs="*", default=None,
                    help="regexes filtering the discovered names")
    ap.add_argument("--exclude", nargs="*", default=["^pilot$"],
                    help="regexes for names to drop")
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--top", type=int, default=8,
                    help="models shown in the PIT / posterior overlay figures")
    ap.add_argument("--no-abc", action="store_true")
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    events = load_events_cached()
    log_total, log_poly, _, _, train_ev, train_poly = observed_vectors(events)
    test_ev, test_poly = ~train_ev.numpy(), ~train_poly.numpy()
    registry = simulator_registry(events)

    found = discover(args.match, set(args.models) if args.models else None)
    for pat in args.exclude or []:
        found = {k: v for k, v in found.items() if not re.search(pat, k)}
    print(f"discovered {len(found)} model posteriors: {', '.join(sorted(found))}\n")

    multi = multi_sim = multi_sim_t = mort_cols = tot_mv = None
    rows, pits, posteriors = [], {}, {}

    if not args.no_abc:
        theta_abc, abc_meta = load_abcsmc_posterior(args.n_pred)
        posteriors["ABC-SMC"] = theta_abc
        pred = MortalitySimulator(events).simulate(theta_abc, subset="All",
                                                   seed=args.seed)
        r_ev, q_ev = eval_predictive(log_total.numpy(), pred["total"].numpy(),
                                     test_ev)
        r_pl, q_pl = eval_predictive(log_poly.numpy(), pred["poly"].numpy(),
                                     test_poly)
        pits["ABC-SMC"] = (q_ev, q_pl)
        rows.append({"model": "ABC-SMC", "family": family_of("ABC-SMC"),
                     "n_params": 19, "budget": ABC_BUDGET,
                     **{f"ev_{k}": v for k, v in r_ev.items()},
                     **{f"poly_{k}": v for k, v in r_pl.items()}})
        print(f"ABC-SMC (step {abc_meta['step']}, ess {abc_meta['ess']:.0f}): "
              f"ev CRPS {r_ev['crps']:.4f}  poly CRPS {r_pl['crps']:.4f}")

    for name, (path, phase) in sorted(found.items()):
        arr = np.array(pd.read_parquet(path)["tensor"].tolist(),
                       dtype=np.float32)
        theta = torch.tensor(arr)
        n_par = theta.shape[1]
        if n_par in (N_PARAMS_MULTI, N_PARAMS_MULTI_T):
            # 19/20-param joint model: score the mortality channel on exactly
            # the univariate masks (phase4_eval's table A) so the row compares
            if multi is None:
                from npe_oddrin.multisim import (MultiImpactSimulator,
                                                 MultiStudentTSimulator)
                multi = load_multi_impacts_cached(events)
                multi_sim = MultiImpactSimulator(events, multi)
                multi_sim_t = MultiStudentTSimulator(events, multi)
                obs_mv = multi_observed_vectors(multi)
                mort_cols = (obs_mv["impact_index"] == 0).numpy()
                tot_mv, _ = multi_event_totals(events, multi)
            sim = multi_sim_t if n_par == N_PARAMS_MULTI_T else multi_sim
            pred = sim.simulate(theta[:args.n_pred], subset="All",
                                seed=args.seed)
            pt = pred["total"].numpy()[:, :, 0]
            pp_ = pred["poly"].numpy()[:, mort_cols]
            y_ev = tot_mv[:, 0].numpy()
        else:
            sim, dim = pick_sim(registry, name, events)
            if n_par < dim:
                print(f"! {name}: posterior has {n_par} params, its simulator "
                      f"needs {dim} -- skipping")
                continue
            pred = sim.simulate(theta[:args.n_pred, :dim], subset="All",
                                seed=args.seed)
            pt, pp_ = pred["total"].numpy(), pred["poly"].numpy()
            y_ev = log_total.numpy()

        r_ev, q_ev = eval_predictive(y_ev, pt, test_ev)
        r_pl, q_pl = eval_predictive(log_poly.numpy(), pp_, test_poly)
        pits[name] = (q_ev, q_pl)
        posteriors[name] = theta
        rows.append({"model": name, "family": family_of(name),
                     "n_params": n_par, "budget": budget_of(name),
                     **{f"ev_{k}": v for k, v in r_ev.items()},
                     **{f"poly_{k}": v for k, v in r_pl.items()}})
        print(f"{name:26s} ev CRPS {r_ev['crps']:.4f} cov90 {r_ev['cov90']:.3f} "
              f"| poly CRPS {r_pl['crps']:.4f} cov90 {r_pl['cov90']:.3f} "
              f"resid_big {r_pl.get('resid_big', float('nan')):+.2f}")

    df = pd.DataFrame(rows).sort_values("poly_crps").reset_index(drop=True)
    df["budget_frac_of_abc"] = df.budget / ABC_BUDGET
    df.to_csv(OUTPUT_DIR / "phase5_comparison.csv", index=False)

    # --- markdown table ----------------------------------------------------
    cols = ["model", "family", "ev_crps", "ev_cov90", "ev_resid_big",
            "poly_crps", "poly_cov90", "poly_resid_big", "budget"]
    md = df[[c for c in cols if c in df]].copy()
    md["budget"] = md.budget.map(
        lambda v: "—" if pd.isna(v) else f"{int(v):,}")
    try:
        md_table = md.to_markdown(index=False, floatfmt=".4f")
    except ImportError:      # `tabulate` is optional; the pod may not have it
        md_table = md.to_string(index=False, float_format=lambda v: f"{v:.4f}")
    with open(OUTPUT_DIR / "phase5_comparison.md", "w") as fh:
        fh.write("# Model comparison — 57 test events, identical masks "
                 "and metric code\n\n")
        fh.write("Each posterior is pushed through its own error model; "
                 "metrics on log(y+10). `resid_big` = mean(observed − "
                 "predictive median) over dimensions with y > 100 — positive "
                 "means underprediction.\n\n")
        fh.write(md_table)
        fh.write("\n")
    with open(OUTPUT_DIR / "phase5_comparison.txt", "w") as fh:
        fh.write("Comparison generated by scripts/phase5_compare.py\n")
        fh.write(f"n_pred = {args.n_pred} posterior draws per model, "
                 f"seed = {args.seed}\n\n")
        fh.write(df.to_string(index=False))
        fh.write("\n\nCaveats carried from earlier phases:\n"
                 "  * ABC-SMC was fitted on mortality + displacement + building "
                 "damage jointly and with the R simulator; the mortality-only "
                 "NPE rows condition on less data.\n"
                 "  * rnpe / npe_ppa condition on per-event SUMMARIES, not the "
                 "full polygon vector.\n"
                 "  * budgets are simulations only; training and MCMC/optimiser "
                 "time are reported per method in phase5_<name>_metrics.txt.\n")

    # --- frontier ----------------------------------------------------------
    if "poly_resid_big" in df:
        fig, ax = plt.subplots(figsize=(9.5, 6.5))
        fams = sorted(df.family.unique())
        cmap = plt.get_cmap("tab10")
        for i, fam in enumerate(fams):
            d = df[df.family == fam]
            ax.scatter(d.poly_crps, d.poly_resid_big, s=64, alpha=0.85,
                       color=cmap(i % 10), label=fam,
                       edgecolor="k" if fam.startswith("reference") else "none",
                       linewidth=1.2, zorder=3)
        for _, r in df.iterrows():
            if pd.notna(r.get("poly_resid_big")):
                ax.annotate(r.model, (r.poly_crps, r.poly_resid_big),
                            fontsize=6.5, xytext=(4, 3),
                            textcoords="offset points")
        ax.axhline(0, ls=":", color="grey", lw=1)
        ax.set_xlabel("test polygon CRPS  (lower = sharper)")
        ax.set_ylabel("test polygon residual, y > 100  (0 = unbiased tail)")
        ax.set_title("Bias vs sharpness — bottom-left is best")
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "phase5_frontier.png", dpi=150)
        plt.close(fig)

    # --- PIT histograms for the leading models -----------------------------
    lead = list(df.model[:args.top])
    n = len(lead)
    if n:
        fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.2), squeeze=False)
        for j, name in enumerate(lead):
            for i, (lab, q) in enumerate(zip(("event totals", "polygons"),
                                             pits[name])):
                axes[i, j].hist(q, bins=20, range=(0, 1), density=True,
                                alpha=0.8, color=f"tab:{'blue' if i else 'green'}")
                axes[i, j].axhline(1.0, color="k", ls="--", lw=1)
                axes[i, j].set_title(f"{name}\n{lab}" if i == 0 else lab,
                                     fontsize=7)
                axes[i, j].set_yticks([])
        fig.suptitle("Randomised-PIT rank histograms (flat = calibrated; "
                     "left-heavy = underprediction)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "phase5_pit.png", dpi=140)
        plt.close(fig)

    # --- mortality-parameter marginals -------------------------------------
    show = [m for m in (["ABC-SMC"] if "ABC-SMC" in posteriors else []) + lead
            if m in posteriors][:args.top + 1]
    if show:
        fig, axes = plt.subplots(3, 4, figsize=(15, 9))
        for k, ax in enumerate(axes.ravel()):
            for name in show:
                th = posteriors[name]
                col = k
                if th.shape[1] in (N_PARAMS_MULTI, N_PARAMS_MULTI_T):
                    col = k       # first 12 columns are the mortality params
                ax.hist(th[:, col].numpy(), bins=40, density=True, alpha=0.4,
                        label=name)
            ax.set_title(PARAM_NAMES[k], fontsize=9)
        axes[0, 0].legend(fontsize=5.5)
        fig.suptitle("Mortality-parameter posterior marginals")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "phase5_posteriors.png", dpi=140)
        plt.close(fig)

    # --- budget ------------------------------------------------------------
    d = df.dropna(subset=["budget"])
    if len(d) > 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, fam in enumerate(sorted(d.family.unique())):
            dd = d[d.family == fam]
            ax.scatter(dd.budget, dd.poly_crps, s=56, alpha=0.85,
                       color=plt.get_cmap("tab10")(i % 10), label=fam)
        for _, r in d.iterrows():
            ax.annotate(r.model, (r.budget, r.poly_crps), fontsize=6.5,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("simulations used")
        ax.set_ylabel("test polygon CRPS")
        ax.set_title("Accuracy against simulation budget")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "phase5_budget.png", dpi=140)
        plt.close(fig)

    print("\n" + md.to_string(index=False))
    print("\nwrote outputs/phase5_comparison.{csv,md,txt} and four figures")
    (OUTPUT_DIR / "phase5_comparison_meta.json").write_text(json.dumps(
        {"n_models": len(df), "n_pred": args.n_pred, "seed": args.seed,
         "models": list(df.model)}, indent=2))


if __name__ == "__main__":
    main()
