"""Phase 11: evidence-led zero-deflation on the Student-t NPE.

The corrected train-only posterior-predictive screen has one 1--99% failure:
``dead_event_share`` is too high in reality (logit -1.128) relative to the base
posterior predictive (median -0.405, lower-tail q=0.0046).  ``top_share`` is
not extreme (q=0.876).  This script therefore adds one narrowly targeted
parameter and no tail/concentration mechanism:

    pi_z ~ U(0, .8)

For a Student-t simulated event with at least two non-empty polygons, and only
when its total is exactly zero, one reported death is added with probability
pi_z.  The same count is assigned to the fixed non-empty polygon with greatest
population-times-MMI exposure.  Single-polygon events and positive-total
events cannot change.  pi_z=0 is exactly the existing 13-parameter Student-t
simulator.

Training is cheap: the channel is applied post hoc to ``simbank_t``.  pi_z
draws and report Bernoulli draws use separate local RNG streams.  The NPE
preprocessing is fitted on the training partition only by ``train_npe``.

Validation order is deliberate:
  1. exact nesting / conservation / RNG tests;
  2. synthetic pi_z recovery and a pi_z=0 negative control;
  3. real-data dead-event-share PPC;
  4. canonical 57-event test metrics, explicitly exploratory and never used
     to choose this mechanism.

Typical GPU run on the pod::

    python scripts/phase11_zerohurdle.py --device cuda

Tests only (does not train)::

    python scripts/phase11_zerohurdle.py --self-test --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import crps_ensemble
from _phase5 import Setup, finalize, test_metrics
from npe_oddrin.config import (LOG_OFFSET, OUTPUT_DIR, TRAIN_DEVICE_ENV,
                               resolve_sim_device)
from npe_oddrin.data import load_events_cached
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import save_model, train_npe
from npe_oddrin.zerohurdle import (
    BANK_PI_SEED, BANK_REPORT_SEED, PI_Z_INDEX, PI_Z_MAX,
    SIM_REPORT_SEED, ZERO_HURDLE_BOUNDS, ZERO_HURDLE_DIM,
    ZERO_HURDLE_PARAM_NAMES, ZeroHurdlePrior, build_zero_hurdle_npe,
    corrected_dead_event_share,
    ZeroHurdleStudentTSimulator, apply_zero_hurdle_counts, augment_log_bank,
    run_exact_tests,
)


# These are intentionally far apart and are all recorded in metadata.
CONTROL_THETA_SEED = 101_003
CONTROL_SIM_SEED = 201_007
CONTROL_POST_SEED = 301_009
REAL_POST_SEED = 401_011
PPC_SEED = 501_013
FIXED_PI_BASE_SEED = 601_027
FIXED_PI_REPORT_SEED = 701_029


def _seed(seed: int) -> None:
    """Seed the global stream only at an explicitly named stage boundary."""

    torch.manual_seed(int(seed))


def _jsonable(x):
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _posterior_column(path: Path) -> torch.Tensor:
    d = pd.read_parquet(path)
    return torch.tensor(np.stack(d[d.columns[0]].to_numpy()),
                        dtype=torch.float32)


def dead_event_share(log_poly: torch.Tensor, sim, subset="Train") -> torch.Tensor:
    """Exact corrected Phase-11 ``dead_event_share`` statistic.

    This mirrors ``phase6_sumscreen.compute_stats``: structural-empty polygons
    are removed, events are eligible only when at least two non-empty polygons
    remain, alive means polygon sum > .5, and the logit clamp is 0.5/K where K
    is the number of non-empty polygon observations.
    """

    empty = sim.poly_empty_mask(subset)
    ev = sim.poly_event_index(subset)[~empty]
    return corrected_dead_event_share(
        log_poly, ~empty, ev, n_events=len(sim.allocation(subset).event_names))


def ppc_summary(values: torch.Tensor, observed: float) -> dict:
    v = values.detach().cpu().to(torch.float64)
    return {
        "observed": float(observed),
        "n_draws": len(v),
        "mean": float(v.mean()),
        "q01": float(v.quantile(0.01)),
        "q50": float(v.quantile(0.50)),
        "q99": float(v.quantile(0.99)),
        # Strict comparison is the convention used by phase6_sumscreen.
        "lower_tail_q": float((v < observed).to(torch.float64).mean()),
        "passes_1_99_screen": bool(
            0.01 <= float((v < observed).to(torch.float64).mean()) <= 0.99),
    }


def run_controls(model, setup, args) -> dict:
    """Synthetic identifiability ladder plus an explicit pi_z=0 control."""

    levels = torch.tensor(args.control_levels, dtype=torch.float32)
    n = len(levels) * args.control_reps
    _seed(args.control_theta_seed)
    # Pair the nuisance/base truths across pi_z rungs.  Differences between
    # rungs then diagnose the new parameter rather than a chance change in the
    # 13 Student-t parameters; simulator noise remains independently drawn.
    base_truth = setup.prior.sample(args.control_reps)[:, :ZERO_HURDLE_DIM]
    truth = base_truth.repeat(len(levels), 1)
    truth[:, PI_Z_INDEX] = levels.repeat_interleave(args.control_reps)
    poly_o, total_o = setup.simulate_train_cols(
        truth, seed=args.control_sim_seed)

    means, q05, q95 = [], [], []
    rows = []
    for k in range(n):
        _seed(args.control_post_seed + k)
        post = model.sample(args.control_post_draws,
                            poly_o[k:k + 1], total_o[k:k + 1])
        p = post[:, PI_Z_INDEX]
        means.append(float(p.mean()))
        q05.append(float(p.quantile(0.05)))
        q95.append(float(p.quantile(0.95)))
        rows.append({
            "replicate": k,
            "truth_pi_z": float(truth[k, PI_Z_INDEX]),
            "posterior_mean_pi_z": means[-1],
            "posterior_q05_pi_z": q05[-1],
            "posterior_q95_pi_z": q95[-1],
        })

    x = truth[:, PI_Z_INDEX].numpy()
    y = np.asarray(means)
    slope = float(np.polyfit(x, y, 1)[0])
    corr = float(np.corrcoef(x, y)[0, 1])
    by_level = {}
    for level in levels.tolist():
        m = np.isclose(x, level)
        by_level[f"{level:.6g}"] = {
            "n": int(m.sum()),
            "posterior_mean_pi_z": float(y[m].mean()),
            "mean_90pct_interval_width": float(
                (np.asarray(q95)[m] - np.asarray(q05)[m]).mean()),
        }
    zero_key = f"{float(levels.min()):.6g}"
    high_key = f"{float(levels.max()):.6g}"
    negative_mean = by_level[zero_key]["posterior_mean_pi_z"]
    separation = (by_level[high_key]["posterior_mean_pi_z"]
                  - negative_mean)
    checks = {
        "recovery_slope": slope >= args.min_control_slope,
        "high_minus_zero": separation >= args.min_control_separation,
        "negative_control_mean": negative_mean <= args.max_negative_mean,
    }
    return {
        "levels": levels.tolist(),
        "reps_per_level": args.control_reps,
        "posterior_draws": args.control_post_draws,
        "slope": slope,
        "pearson": corr,
        "high_minus_zero": separation,
        "negative_control_mean": negative_mean,
        "thresholds": {
            "min_slope": args.min_control_slope,
            "min_high_minus_zero": args.min_control_separation,
            "max_negative_mean": args.max_negative_mean,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "by_level": by_level,
        "rows": rows,
    }


def run_dead_event_ppc(post, setup, args) -> dict:
    n = min(args.ppc_draws, len(post))
    observed = float(dead_event_share(setup.poly_x_o, setup.sim, "Train")[0])

    # Paired draws isolate what the reporting channel itself changes: the base
    # simulation seed and first 13 posterior parameters are identical.
    variant = setup.sim.simulate(post[:n], subset="Train", seed=args.ppc_seed)
    nested_theta = post[:n].clone()
    nested_theta[:, PI_Z_INDEX] = 0.0
    nested = setup.sim.simulate(nested_theta, subset="Train", seed=args.ppc_seed)
    v = dead_event_share(variant["poly"], setup.sim, "Train")
    z = dead_event_share(nested["poly"], setup.sim, "Train")
    out = {
        "definition": ("logit dead fraction among training events with >=2 "
                       "non-empty polygons; logit clamp 0.5/K"),
        "selection_uses_observed_outcomes": False,
        "observed": observed,
        "variant": ppc_summary(v, observed),
        "paired_pi_z_zero_same_theta": ppc_summary(z, observed),
        "paired_mean_shift": float((v - z).mean()),
        "fraction_paired_changed": float((v != z).to(torch.float64).mean()),
        "injected_reports": int(variant["injected"].sum()),
    }

    base_path = Path(args.base_posterior)
    if base_path.exists():
        base_post = _posterior_column(base_path)[:n, :13]
        base_theta = torch.cat(
            [base_post, torch.zeros(len(base_post), 1)], dim=1)
        base_pred = setup.sim.simulate(base_theta, subset="Train",
                                       seed=args.ppc_seed)
        base_stat = dead_event_share(base_pred["poly"], setup.sim, "Train")
        out["saved_student_t_reference"] = {
            "posterior_path": str(base_path),
            **ppc_summary(base_stat, observed),
        }
    else:
        out["saved_student_t_reference"] = {
            "posterior_path": str(base_path), "available": False}
    return out


def _polygon_crps_views(setup, pred_poly: np.ndarray) -> dict:
    """Overall/nonempty and equal-event CRPS on canonical test polygons."""

    y = setup.log_poly[~setup.train_poly].numpy()
    scores = crps_ensemble(y, pred_poly[:, ~setup.train_poly.numpy()])
    ev = setup.sim.poly_event_index("Test").numpy()
    nonempty = ~setup.sim.poly_empty_mask("Test").numpy()

    def equal_event(mask):
        vals = [scores[(ev == e) & mask].mean() for e in np.unique(ev)
                if bool(((ev == e) & mask).any())]
        return float(np.mean(vals))

    return {
        "poly_crps_overall": float(scores.mean()),
        "poly_crps_structurally_nonempty": float(scores[nonempty].mean()),
        "poly_crps_equal_event": equal_event(np.ones(len(ev), dtype=bool)),
        "poly_crps_equal_event_structurally_nonempty": equal_event(nonempty),
    }


def fixed_pi_sensitivity(post, setup, args) -> dict:
    """Post-selection oracle/control table; never valid for model tuning.

    One base Student-t simulation is shared across the grid, and each pi value
    sees the same reporting uniforms.  Thus changes are paired effects of the
    channel rather than Monte Carlo changes in base mortality.  Test scores are
    deliberately emitted only after the train-PPC-selected model has been fit.
    """

    n = min(args.fixed_pi_draws, len(post))
    base = setup.sim.base.simulate(
        post[:n, :13], subset="All", seed=args.fixed_pi_base_seed,
        log_scale=False)
    alloc = setup.sim.allocation("All")
    train_poly = setup.poly_is_train
    test_poly = ~train_poly
    obs_train = float(dead_event_share(setup.poly_x_o, setup.sim, "Train")[0])
    obs_test_log = setup.log_poly[~setup.train_poly][None, :]
    obs_test = float(dead_event_share(obs_test_log, setup.sim, "Test")[0])

    rows = []
    for pi in args.fixed_pi_grid:
        # Reusing this seed provides common uniforms and nested report sets as
        # pi increases.  The local generator never changes base simulation RNG.
        g = torch.Generator(device="cpu").manual_seed(
            args.fixed_pi_report_seed)
        total, poly, injected = apply_zero_hurdle_counts(
            base["total"], base["poly"], float(pi), alloc.target,
            generator=g, eligible_event=alloc.eligible_event)
        lp = torch.log(poly + LOG_OFFSET)
        lt = torch.log(total + LOG_OFFSET)
        tr_stat = dead_event_share(lp[:, train_poly], setup.sim, "Train")
        te_stat = dead_event_share(lp[:, test_poly], setup.sim, "Test")
        # test_metrics' randomized PIT has its own fixed auxiliary seed at each
        # rung; CRPS itself is deterministic.
        metric = test_metrics(setup, lt.numpy(), lp.numpy())
        rows.append({
            "fixed_pi_z": float(pi),
            "n_draws": n,
            "injected_reports": int(injected.sum()),
            **_polygon_crps_views(setup, lp.numpy()),
            "event_crps": metric["ev_crps"],
            "train_dead_event_observed": obs_train,
            "train_dead_event_q50": float(tr_stat.median()),
            "train_dead_event_lower_tail_q": float(
                (tr_stat < obs_train).to(torch.float64).mean()),
            "test_dead_event_observed": obs_test,
            "test_dead_event_q50": float(te_stat.median()),
            "test_dead_event_lower_tail_q": float(
                (te_stat < obs_test).to(torch.float64).mean()),
        })
    return {
        "status": ("post-selection exploratory oracle/control; canonical test "
                   "outcomes must not tune pi_z or select the model"),
        "paired_common_base_simulation": True,
        "paired_common_reporting_uniforms": True,
        "base_seed": args.fixed_pi_base_seed,
        "reporting_seed": args.fixed_pi_report_seed,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="npe_zerohurdle_t")
    ap.add_argument("--device", default="cuda",
                    choices=("cpu", "cuda", "auto"))
    ap.add_argument("--max-sims", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=17,
                    help="model initialisation and training split seed")
    ap.add_argument("--bank-pi-seed", type=int, default=BANK_PI_SEED)
    ap.add_argument("--bank-report-seed", type=int, default=BANK_REPORT_SEED)
    ap.add_argument("--sim-report-seed", type=int, default=SIM_REPORT_SEED)
    ap.add_argument("--post-samples", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=1000)
    ap.add_argument("--ppc-draws", type=int, default=1000)
    ap.add_argument("--ppc-seed", type=int, default=PPC_SEED)
    ap.add_argument("--base-posterior", type=Path,
                    default=OUTPUT_DIR / "phase2_npe_student_posterior.parquet")
    ap.add_argument("--fixed-pi-grid", type=float, nargs="+",
                    default=(0.0, 0.2, 0.4, 0.6, 0.8))
    ap.add_argument("--fixed-pi-draws", type=int, default=1000)
    ap.add_argument("--fixed-pi-base-seed", type=int,
                    default=FIXED_PI_BASE_SEED)
    ap.add_argument("--fixed-pi-report-seed", type=int,
                    default=FIXED_PI_REPORT_SEED)
    ap.add_argument("--skip-fixed-pi-sensitivity", action="store_true")
    ap.add_argument("--control-levels", type=float, nargs="+",
                    default=(0.0, 0.2, 0.5))
    ap.add_argument("--control-reps", type=int, default=8)
    ap.add_argument("--control-post-draws", type=int, default=500)
    ap.add_argument("--control-theta-seed", type=int,
                    default=CONTROL_THETA_SEED)
    ap.add_argument("--control-sim-seed", type=int, default=CONTROL_SIM_SEED)
    ap.add_argument("--control-post-seed", type=int, default=CONTROL_POST_SEED)
    ap.add_argument("--min-control-slope", type=float, default=0.15)
    ap.add_argument("--min-control-separation", type=float, default=0.08)
    ap.add_argument("--max-negative-mean", type=float, default=0.30)
    ap.add_argument("--skip-controls", action="store_true")
    ap.add_argument("--allow-failed-controls", action="store_true")
    ap.add_argument("--no-explicit-dead-summary", action="store_true",
                    help="ablation: use the original 128-D generic context")
    ap.add_argument("--self-test", action="store_true",
                    help="run exact tests and exit; never trains")
    args = ap.parse_args()

    if min(args.control_levels) != 0.0:
        ap.error("--control-levels must include 0 for the negative control")
    if max(args.control_levels) <= 0.0:
        ap.error("--control-levels must include a positive identifiability rung")
    if any(p < 0.0 or p > PI_Z_MAX for p in args.fixed_pi_grid):
        ap.error(f"--fixed-pi-grid values must lie in [0, {PI_Z_MAX}]")

    dev = resolve_sim_device(args.device)
    if args.self_test:
        tests = run_exact_tests(load_events_cached(), device=dev)
        print(json.dumps(tests, indent=2))
        return

    # Both simulation and network training follow the explicit CLI choice.
    # In particular, --device cuda cannot silently train the flow on CPU.
    os.environ[TRAIN_DEVICE_ENV] = str(dev)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    t_start = time.time()
    setup = Setup("t", max_sims=args.max_sims)
    setup.sim = ZeroHurdleStudentTSimulator(
        setup.events, device=dev, reporting_seed=args.sim_report_seed)
    setup.dim = ZERO_HURDLE_DIM
    setup.bounds = ZERO_HURDLE_BOUNDS
    setup.param_names = ZERO_HURDLE_PARAM_NAMES
    setup.prior = ZeroHurdlePrior()
    setup.transform = ParamTransform(setup.dim, setup.bounds)

    alloc = setup.sim.allocation("Train")
    pi, poly_aug, total_aug, bank_info = augment_log_bank(
        setup.poly_tr, setup.total_tr, alloc.target,
        eligible_event=alloc.eligible_event,
        pi_seed=args.bank_pi_seed, reporting_seed=args.bank_report_seed)
    theta_aug = torch.cat([setup.theta, pi], dim=1)
    # Replace Setup's base-bank views so all generic validation helpers (and
    # any future caller) see the actual model trained here.
    setup.theta = theta_aug
    setup.poly_tr = poly_aug
    setup.total_tr = total_aug

    # Hard bank invariants: exact pi=0 nesting is tested independently; here
    # ensure changed event/polygon count mass agrees and ineligible events did
    # not move in this realised augmented bank.
    base_total = (setup.bank["total"][:, setup.train_ev_mask].exp()
                  - LOG_OFFSET).clamp_min(0).round()
    aug_total = (total_aug.exp() - LOG_OFFSET).clamp_min(0).round()
    base_poly = (setup.bank["poly"][:, setup.poly_is_train].exp()
                 - LOG_OFFSET).clamp_min(0).round()
    aug_poly = (poly_aug.exp() - LOG_OFFSET).clamp_min(0).round()
    dt, dp = aug_total - base_total, aug_poly - base_poly
    assert torch.equal(dt.sum(1), dp.sum(1)), "event/polygon additions differ"
    assert not bool((dt[:, ~alloc.eligible_event] != 0).any()), (
        "single-polygon event was modified")
    assert bool(((dt == 0) | (dt == 1)).all()), "event increment not in {0,1}"

    print(f"bank: {setup.n_bank} simbank_t rows -> {setup.dim} parameters; "
          f"{bank_info['injected_event_cells']} reports injected among "
          f"{bank_info['eligible_zero_event_cells']} eligible base-zero cells; "
          f"device={dev}", flush=True)
    print(f"allocation: {int(alloc.eligible_event.sum())}/"
          f"{len(alloc.eligible_event)} train events eligible (>=2 non-empty "
          f"polygons), digest={alloc.digest[:12]}", flush=True)

    # Requirement: seed immediately before construction.  train_npe reseeds
    # the split/optimisation stream to the same recorded seed.
    _seed(args.seed)
    explicit_summary = not args.no_explicit_dead_summary
    model = build_zero_hurdle_npe(
        setup.events, explicit_dead_summary=explicit_summary,
        subset="Train", use_poly=True, transform=setup.transform)
    t_train = time.time()
    hist = train_npe(
        model, theta_aug, poly_aug, total_aug, batch_size=args.batch_size,
        max_epochs=args.epochs, patience=args.patience, seed=args.seed)
    train_minutes = (time.time() - t_train) / 60

    seed_meta = {
        "model_and_split": args.seed,
        "bank_pi": args.bank_pi_seed,
        "bank_reporting": args.bank_report_seed,
        "simulator_reporting_default": args.sim_report_seed,
        "control_theta": args.control_theta_seed,
        "control_base_sim": args.control_sim_seed,
        "control_posterior_start": args.control_post_seed,
        "real_posterior": REAL_POST_SEED,
        "ppc": args.ppc_seed,
        "fixed_pi_base": args.fixed_pi_base_seed,
        "fixed_pi_reporting": args.fixed_pi_report_seed,
    }
    if explicit_summary:
        dead_emb = model.embedding
        embedding_meta = {
            "type": "hierarchical_plus_dead_event_share",
            "base_context_dim": 128,
            "context_dim": 129,
            "summary": ("corrected logit dead fraction among events with >=2 "
                        "non-empty polygons; alive iff polygon sum > 0.5; "
                        "clamp 0.5/K"),
            "summary_input": "polygon counts and fixed design only",
            "summary_normalization": "NPE training partition only",
            "summary_train_mean": float(dead_emb.dead_summary_mean),
            "summary_train_std": float(dead_emb.dead_summary_std),
            "loader": "npe_oddrin.zerohurdle.load_zero_hurdle_model",
        }
    else:
        embedding_meta = {
            "type": "hierarchical", "context_dim": 128,
            "ablation": "explicit dead-event summary disabled",
            "loader": "npe_oddrin.zerohurdle.load_zero_hurdle_model",
        }
    checkpoint_meta = {
        "phase": 11,
        "method": "student_t_multi_event_zero_reporting_hurdle",
        "n_sims": setup.n_bank,
        "base_bank": "simbank_t (13 parameters), transformed post hoc",
        "bank": bank_info,
        "allocation": alloc.metadata(),
        "eligibility": "base total == 0 AND >=2 non-empty polygons",
        "pi_z_prior": [0.0, PI_Z_MAX],
        "normalization": "embedding and flow fitted on train split only",
        "embedding": embedding_meta,
        "device": str(dev),
        "seeds": seed_meta,
        "best_val": hist["best_val"],
        "train_minutes": train_minutes,
    }
    save_model(model, args.name, meta=checkpoint_meta)
    print(f"trained in {train_minutes:.1f} min; best validation NLL "
          f"{hist['best_val']:.4f}", flush=True)

    controls = {"skipped": True}
    if not args.skip_controls:
        controls = run_controls(model, setup, args)
        ctrl_path = OUTPUT_DIR / f"phase11_{args.name}_controls.json"
        ctrl_path.write_text(json.dumps(_jsonable(controls), indent=2))
        print(f"controls: slope={controls['slope']:+.3f}, high-zero="
              f"{controls['high_minus_zero']:+.3f}, negative mean="
              f"{controls['negative_control_mean']:.3f}, "
              f"passed={controls['passed']}", flush=True)
        if not controls["passed"] and not args.allow_failed_controls:
            raise RuntimeError(
                f"synthetic controls failed; see {ctrl_path}. Real-data fit "
                "stopped. Use --allow-failed-controls only for debugging.")

    _seed(REAL_POST_SEED)
    post = model.sample(args.post_samples, setup.poly_x_o, setup.event_x_o)
    pz = post[:, PI_Z_INDEX]
    pz_summary = {
        "mean": float(pz.mean()), "sd": float(pz.std()),
        "q05": float(pz.quantile(0.05)),
        "q50": float(pz.quantile(0.50)),
        "q95": float(pz.quantile(0.95)),
        "p_below_0p05": float((pz < 0.05).float().mean()),
    }
    ppc = run_dead_event_ppc(post, setup, args)
    print("dead_event_share PPC:")
    for label in ("variant", "paired_pi_z_zero_same_theta",
                  "saved_student_t_reference"):
        row = ppc[label]
        if row.get("available", True):
            print(f"  {label:30s} q50={row['q50']:+.3f}  "
                  f"q(obs)={row['lower_tail_q']:.4f}  "
                  f"pass={row['passes_1_99_screen']}")

    fixed_pi = {"skipped": True}
    if not args.skip_fixed_pi_sensitivity:
        fixed_pi = fixed_pi_sensitivity(post, setup, args)
        pd.DataFrame(fixed_pi["rows"]).to_csv(
            OUTPUT_DIR / f"phase11_{args.name}_fixed_pi_oracle.csv",
            index=False)
        print("fixed-pi post-selection sensitivity (NOT for tuning):")
        for row in fixed_pi["rows"]:
            print(f"  pi={row['fixed_pi_z']:.1f}  poly CRPS="
                  f"{row['poly_crps_overall']:.6f}  equal-event="
                  f"{row['poly_crps_equal_event']:.6f}  train dead q="
                  f"{row['train_dead_event_lower_tail_q']:.4f}  test dead q="
                  f"{row['test_dead_event_lower_tail_q']:.4f}")

    extra = [
        "EVIDENCE / SCOPE:",
        "  corrected sole 1--99% failure: dead_event_share q=0.0046;",
        "  top_share q=0.876 is non-extreme and is not targeted.",
        "  channel eligibility: base total exactly zero AND event has >=2",
        "  non-empty polygons (the exact corrected diagnostic stratum).",
        "  positive totals and single-polygon events cannot change.",
        f"  pi_z ~ U(0, {PI_Z_MAX}); pi_z=0 exactly nests Student-t NPE.",
        "  injected count allocated to max sum(round(pop)*max-MMI) polygon;",
        "  fixed design only, lowest polygon-index tie break, never empty.",
        "",
        f"bank rows                         {setup.n_bank}",
        f"bank injected / eligible zeros   "
        f"{bank_info['injected_event_cells']} / "
        f"{bank_info['eligible_zero_event_cells']}",
        f"allocation digest                 {alloc.digest}",
        f"training device                   {dev}",
        "normalization                     train partition only",
        f"embedding                         {embedding_meta}",
        f"best validation NLL               {hist['best_val']:.4f}",
        f"training minutes                  {train_minutes:.2f}",
        f"synthetic controls passed         {controls.get('passed', 'skipped')}",
        "",
        f"pi_z posterior                    {pz_summary}",
        f"dead-event PPC variant            {ppc['variant']}",
        f"dead-event PPC paired pi_z=0      "
        f"{ppc['paired_pi_z_zero_same_theta']}",
        f"fixed-pi oracle/control            {fixed_pi.get('status', 'skipped')}",
        "",
        "INTERPRETATION GUARD:",
        "  selection used train-only PPC and design covariates. Canonical",
        "  57-event test metrics below are exploratory evaluation only and",
        "  must not be used to select/tune this mechanism.",
    ]
    header = (
        "Student-t NPE plus a minimal multi-polygon zero-event reporting "
        "hurdle.\nNested at pi_z=0; post-hoc simbank_t transformation; no new "
        "scientific simulations.\nCANONICAL TEST EVALUATION IS EXPLORATORY: "
        "the model was selected from the corrected training PPC only.")
    metrics = finalize(
        args.name, post, setup, header=header, extra_lines=extra,
        n_pred=args.n_pred, sim=setup.sim,
        param_names=ZERO_HURDLE_PARAM_NAMES, seed=args.ppc_seed + 1,
        phase="11")

    diagnostics = {
        **checkpoint_meta,
        "exact_tests": run_exact_tests(),
        "controls": controls,
        "pi_z_posterior": pz_summary,
        "dead_event_share_ppc": ppc,
        "fixed_pi_post_selection_sensitivity": fixed_pi,
        "canonical_test_evaluation": {
            "status": "exploratory; not used for mechanism selection",
            "metrics": metrics,
        },
        "wall_minutes": (time.time() - t_start) / 60,
    }
    meta_path = OUTPUT_DIR / f"phase11_{args.name}_meta.json"
    meta_path.write_text(json.dumps(_jsonable(diagnostics), indent=2))
    pd.DataFrame([
        {"model": k, **{kk: vv for kk, vv in v.items()
                        if isinstance(vv, (bool, int, float))}}
        for k, v in ppc.items() if isinstance(v, dict) and "q50" in v
    ]).to_csv(OUTPUT_DIR / f"phase11_{args.name}_dead_event_ppc.csv",
              index=False)
    print(f"wrote outputs/phase11_{args.name}_* and cache/{args.name}.pt")


if __name__ == "__main__":
    main()
