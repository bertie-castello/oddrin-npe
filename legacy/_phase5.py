"""Shared setup / finalisation for the Phase 5 and Phase 6 scripts.

Every method ends the same way -- push a posterior through its own error model,
score it on the same masks as Phase 3, and write the same four artefacts
(posterior parquet, predictive parquet, predictive-check png, metrics txt) under
`phase<N>_<name>_*`. Keeping that here means each method script contains only
the method.

Artefact naming is deliberate: `phase5_compare.py` discovers models by globbing
`phase{2,4,5,6}_*_posterior.parquet`, so anything written through `finalize`
joins the comparison table automatically. Phase 6 scripts pass `phase="6"`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import torch

from _common import (crps_ensemble, metrics_block, pred_plot, randomized_pit,
                     tail_diagnostics, threshold_weighted_crps)
from npe_oddrin import simbank
from npe_oddrin.config import (LOG_OFFSET, OUTPUT_DIR, PARAM_NAMES,
                               UNIFORM_BOUNDS)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.gbi import renumber_events
from npe_oddrin.latentpoly import (LATENTPOLY_BOUNDS, LATENTPOLY_PARAM_NAMES,
                                   LATENTPOLY_T_BOUNDS,
                                   LATENTPOLY_T_PARAM_NAMES, LatentPolyPrior,
                                   LatentPolySimulator,
                                   LatentPolyStudentTSimulator,
                                   LatentPolyTPrior)
from npe_oddrin.polyerr import (PolyErrPrior, PolygonReportingErrorSimulator,
                                polyerr_bounds, polyerr_names)
from npe_oddrin.priors import Prior
from npe_oddrin.robust_sim import (CONTAMX_FEATURES, NU_MAX, NU_MIN,
                                   CovariateContaminatedSimulator,
                                   CovContamPrior, StudentTPrior,
                                   StudentTSimulator, contamx_bounds,
                                   contamx_names)
from npe_oddrin.simulator import MortalitySimulator
from npe_oddrin.twoscale import (TWOSCALE_BOUNDS, TWOSCALE_PARAM_NAMES,
                                 TWOSCALE_T_BOUNDS, TWOSCALE_T_PARAM_NAMES,
                                 MagRangeSimulator,
                                 MagRangeStudentTSimulator, TwoScalePrior,
                                 TwoScaleSimulator,
                                 TwoScaleStudentTSimulator, TwoScaleTPrior)

# variant -> (simulator class, prior factory, bank subdir, n_params, bounds,
#             parameter names). "t" is the champion npe_student model, so a
#             Phase 5 method run on it is a controlled improvement on the best
#             existing row rather than on the plain baseline.
#
# "contamx" (Phase 6) reuses the BASE bank: its contamination channel acts on
# reported counts downstream of the simulator, so it is applied post hoc and
# costs no new simulations. Setup loads 12-column thetas for it; the script
# augments them.
VARIANTS = {
    "base": (MortalitySimulator, Prior, "simbank", 12, UNIFORM_BOUNDS,
             PARAM_NAMES),
    "t": (StudentTSimulator, StudentTPrior, "simbank_t", 13,
          {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}, PARAM_NAMES + ["nu"]),
    "contamx": (CovariateContaminatedSimulator, CovContamPrior, "simbank",
                12 + 2 + len(CONTAMX_FEATURES), contamx_bounds(),
                contamx_names()),
    # Phase 7: two-scale local field. "twoscale" is nested in "base" at w = 0
    # and "twoscale_t" in "t", so each has an exact null model already in the
    # comparison table (npe_subnat and npe_student respectively).
    "twoscale": (TwoScaleSimulator, TwoScalePrior, "simbank_twoscale", 13,
                 TWOSCALE_BOUNDS, TWOSCALE_PARAM_NAMES),
    "twoscale_t": (TwoScaleStudentTSimulator, TwoScaleTPrior,
                   "simbank_twoscale_t", 14, TWOSCALE_T_BOUNDS,
                   TWOSCALE_T_PARAM_NAMES),
    # Phase 7b: magnitude-scaled GRF range. Parameter vector is UNCHANGED from
    # base / t -- rho_e is a fixed function of the event, not of theta -- so
    # these are nested with npe_subnat and npe_student respectively.
    "magrho": (MagRangeSimulator, Prior, "simbank_magrho", 12, UNIFORM_BOUNDS,
               PARAM_NAMES),
    "magrho_t": (MagRangeStudentTSimulator, StudentTPrior, "simbank_magrho_t",
                 13, {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)},
                 PARAM_NAMES + ["nu"]),
    # Phase 9: per-polygon multiplicative reporting error. Like "contamx" it
    # reuses the BASE bank -- the channel acts on reported counts downstream of
    # the simulator, so it is applied post hoc and costs no new simulations.
    # Setup loads 12-column thetas; the script augments them.
    "polyerr": (PolygonReportingErrorSimulator, PolyErrPrior, "simbank", 13,
                polyerr_bounds(), polyerr_names()),
    # Phase 10: additive polygon random effect on the LATENT damage. Unlike
    # "polyerr" / "contamx" this needs its OWN bank -- the effect enters before
    # the fragility link, so it cannot be applied post hoc. Nested at s_p = 0
    # in npe_subnat and npe_student respectively, exactly as twoscale is.
    "latentpoly": (LatentPolySimulator, LatentPolyPrior, "simbank_latentpoly",
                   13, LATENTPOLY_BOUNDS, LATENTPOLY_PARAM_NAMES),
    "latentpoly_t": (LatentPolyStudentTSimulator, LatentPolyTPrior,
                     "simbank_latentpoly_t", 14, LATENTPOLY_T_BOUNDS,
                     LATENTPOLY_T_PARAM_NAMES),
}


class Setup:
    """Everything the Phase 5 scripts share: events, masks, bank, observation."""

    def __init__(self, variant="base", max_sims=None, load_bank=True):
        sim_cls, prior_cls, bank_sub, dim, bounds, names = VARIANTS[variant]
        self.variant = variant
        self.dim = dim
        self.bounds = bounds
        self.param_names = names
        self.events = load_events_cached()
        self.sim = sim_cls(self.events)
        self.prior = prior_cls()
        self.transform = ParamTransform(dim, bounds)

        self.train_ev_mask = torch.tensor(
            [e.flag == "Train" for e in self.events])
        poly_event_all = self.sim.poly_event_index("All")
        self.poly_is_train, self.ev_idx_tr = renumber_events(
            poly_event_all, self.train_ev_mask)
        self.n_ev = int(self.train_ev_mask.sum())

        (self.log_total, self.log_poly, _, _,
         self.train_ev, self.train_poly) = observed_vectors(self.events)
        self.poly_x_o = self.log_poly[self.train_poly][None, :].contiguous()
        self.event_x_o = self.log_total[self.train_ev][None, :].contiguous()

        self.bank = None
        if load_bank:
            from npe_oddrin.config import CACHE_DIR
            self.bank = simbank.load(max_sims, bank_dir=CACHE_DIR / bank_sub)
            self.n_bank = self.bank["theta"].shape[0]
            self.poly_tr = self.bank["poly"][:, self.poly_is_train].contiguous()
            self.total_tr = self.bank["total"][:, self.train_ev_mask].contiguous()
            self.theta = self.bank["theta"]

    def simulate_train_cols(self, theta, seed=None):
        """Simulate and return only the train-event columns."""
        out = self.sim.simulate(theta, subset="All", seed=seed)
        return (out["poly"][:, self.poly_is_train].contiguous(),
                out["total"][:, self.train_ev_mask].contiguous())


def heldout_predictive_scores(sample_fn, setup, n_obs=20, n_draw=200, seed=1):
    """Mean proper predictive scores on fresh SIMULATED observations.

    `sample_fn(poly_tr_row, total_tr_row, n) -> theta (n, dim)`. Simulated
    observations mean the model is well specified, so this measures sharpness
    given correctness -- the right criterion for choosing a temperature.
    """
    torch.manual_seed(seed)
    th = setup.prior.sample(n_obs)[:, :setup.dim]
    # Keep prior parameters and simulator noise on distinct RNG streams.
    # Resetting to the same seed after drawing theta couples sigma's Uniform
    # draw to the first event-error Normal draw and invalidates held-out data.
    poly_tr, total_tr = setup.simulate_train_cols(th, seed=seed + 10_000_019)
    vals, tail_vals = [], []
    for k in range(n_obs):
        post = sample_fn(poly_tr[k:k + 1], total_tr[k:k + 1], n_draw)
        pred = setup.sim.simulate(post[:, :setup.dim], subset="All",
                                  seed=1000 * seed + k)
        pp = pred["poly"][:, setup.poly_is_train].numpy()
        yy = poly_tr[k].numpy()
        vals.append(crps_ensemble(yy, pp).mean())
        tail_vals.append(threshold_weighted_crps(yy, pp, 100).mean())
    return {"crps": float(np.mean(vals)),
            "twcrps100": float(np.mean(tail_vals))}


def heldout_crps(sample_fn, setup, n_obs=20, n_draw=200, seed=1):
    """Backward-compatible scalar wrapper around heldout_predictive_scores."""
    return heldout_predictive_scores(sample_fn, setup, n_obs, n_draw,
                                     seed)["crps"]


def sbc_coverage(sample_fn, setup, n_obs=60, n_draw=400, seed=2):
    """Parameter-space central-interval coverage on simulated observations."""
    torch.manual_seed(seed)
    th = setup.prior.sample(n_obs)[:, :setup.dim]
    poly_tr, total_tr = setup.simulate_train_cols(th, seed=seed + 10_000_019)
    c50 = c90 = c95 = 0.0
    for k in range(n_obs):
        post = sample_fn(poly_tr[k:k + 1], total_tr[k:k + 1], n_draw)
        q = (post[:, :setup.dim] < th[k][None, :]).float().mean(0)
        c50 += ((q >= 0.25) & (q <= 0.75)).float().mean().item()
        c90 += ((q >= 0.05) & (q <= 0.95)).float().mean().item()
        c95 += ((q >= 0.025) & (q <= 0.975)).float().mean().item()
    return c50 / n_obs, c90 / n_obs, c95 / n_obs


def test_metrics(setup, pred_total, pred_poly):
    """Phase-3-comparable test-set metrics, so new rows drop straight into the
    published table."""
    out = {}
    for tag, y, p, train in (("ev", setup.log_total.numpy(), pred_total,
                              setup.train_ev.numpy()),
                             ("poly", setup.log_poly.numpy(), pred_poly,
                              setup.train_poly.numpy())):
        mask = ~train
        yv, pv = y[mask], p[:, mask]
        med = np.median(pv, axis=0)
        q = randomized_pit(yv, pv)
        big = yv > np.log(100 + LOG_OFFSET)
        out[f"{tag}_crps"] = float(crps_ensemble(yv, pv).mean())
        out[f"{tag}_cov50"] = float(((q >= 0.25) & (q <= 0.75)).mean())
        out[f"{tag}_cov90"] = float(((q >= 0.05) & (q <= 0.95)).mean())
        out[f"{tag}_cov95"] = float(((q >= 0.025) & (q <= 0.975)).mean())
        out[f"{tag}_resid_mean"] = float((yv - med).mean())
        out.update({f"{tag}_{k}": v
                    for k, v in tail_diagnostics(yv, pv).items()})
        if big.any():
            # Historical descriptive metric.  The subset is selected by the
            # realised outcome, so its well-specified null is positive.
            out[f"{tag}_resid_big"] = float((yv - med)[big].mean())
            out[f"{tag}_frac_above_big"] = float(((yv - med) > 0)[big].mean())
    return out


def finalize(name, post, setup, *, header="", extra_lines=(), n_pred=1000,
             sim=None, param_names=None, seed=11, plot_posterior=True,
             phase="5"):
    """Predictive check + metrics + parquet, under phase<phase>_<name>_*.

    Returns the test-set metric dict (also written into the txt file).
    """
    sim = sim or setup.sim
    names = param_names or setup.param_names
    # seed=  (rather than a bare torch.manual_seed) also clears the GRF
    # samplers' buffered half-pairs, without which two identical calls can
    # differ -- see MortalitySimulator.reset_rng_buffers
    pred = sim.simulate(post[:n_pred, :setup.dim], subset="All", seed=seed)
    pt, pp = pred["total"].numpy(), pred["poly"].numpy()

    if plot_posterior:
        d = post.shape[1]
        ncol = 4
        nrow = int(np.ceil(d / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.4 * nrow),
                                 squeeze=False)
        for k, ax in enumerate(axes.ravel()):
            if k >= d:
                ax.axis("off")
                continue
            ax.hist(post[:, k].numpy(), bins=40, density=True, alpha=0.8)
            ax.set_title(names[k] if k < len(names) else f"p{k}", fontsize=9)
        fig.suptitle(f"{name}: posterior marginals")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"phase{phase}_{name}_posteriors.png", dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], setup.log_total.numpy(), pt, setup.train_ev.numpy(),
              f"{name} -- TOTAL")
    pred_plot(axes[1], setup.log_poly.numpy(), pp, setup.train_poly.numpy(),
              f"{name} -- SUBNATIONAL")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"phase{phase}_{name}_predcheck.png", dpi=150)
    plt.close(fig)

    m = test_metrics(setup, pt, pp)
    with open(OUTPUT_DIR / f"phase{phase}_{name}_metrics.txt", "w") as fh:
        if header:
            fh.write(header.rstrip() + "\n\n")
        for line in extra_lines:
            fh.write(line.rstrip() + "\n")
        if extra_lines:
            fh.write("\n")
        fh.write("posterior means:\n")
        for k in range(post.shape[1]):
            pn = names[k] if k < len(names) else f"p{k}"
            fh.write(f"  {pn:22s} {post[:, k].mean():+.3f} "
                     f"(sd {post[:, k].std():.3f})\n")
        fh.write("\ntest-set metrics (phase3 masks):\n")
        for k, v in m.items():
            fh.write(f"  {k:22s} {v:+.4f}\n")
        fh.write("\n== own-model predictive ==\n")
        metrics_block(setup.log_total.numpy(), pt, setup.train_ev.numpy(),
                      "total / train", fh)
        metrics_block(setup.log_total.numpy(), pt, ~setup.train_ev.numpy(),
                      "total / test", fh)
        metrics_block(setup.log_poly.numpy(), pp, setup.train_poly.numpy(),
                      "subnat / train", fh)
        metrics_block(setup.log_poly.numpy(), pp, ~setup.train_poly.numpy(),
                      "subnat / test", fh)

    pd.DataFrame({"tensor": post.numpy().tolist()}).to_parquet(
        OUTPUT_DIR / f"phase{phase}_{name}_posterior.parquet")
    pd.DataFrame({"tensor": pp.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase{phase}_{name}_predictive_poly.parquet")
    pd.DataFrame({"tensor": pt.tolist()}).to_parquet(
        OUTPUT_DIR / f"phase{phase}_{name}_predictive_total.parquet")
    print(f"[{name}] test  ev CRPS {m['ev_crps']:.4f} cov90 {m['ev_cov90']:.3f} "
          f"resid_big {m.get('ev_resid_big', float('nan')):+.2f} | "
          f"poly CRPS {m['poly_crps']:.4f} cov90 {m['poly_cov90']:.3f} "
          f"resid_big {m.get('poly_resid_big', float('nan')):+.2f}", flush=True)
    return m
