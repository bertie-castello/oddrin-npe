"""Independent-stream SBC for Student-t NPE members and their equal mixture.

This script never reads real/test outcomes.  It draws theta and simulator noise
from distinct RNG streams, evaluates every saved member on the same simulated
observations, and reports per-parameter as well as aggregate calibration.  The
equal ensemble takes the same number of posterior draws from every member;
weights are fixed before SBC and are not tuned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from scipy.stats import chisquare, cramervonmises

from _phase5 import Setup
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.npe import load_model
from npe_oddrin.robust_sim import StudentTSimulator


def randomized_sbc_rank(samples: np.ndarray, truth: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """Continuous randomized rank with exact finite-ensemble calibration.

    For L posterior draws the unrandomized rank is discrete on {0,...,L};
    testing rank/L against a continuous Uniform distribution gives invalid
    Cramer--von Mises p-values and slightly biased coverage.  Randomizing ties
    and then jittering within one of the L+1 rank cells gives an exact U(0,1)
    variate under exchangeability.
    """

    x = np.asarray(samples)
    t = np.asarray(truth)
    if x.ndim != 2 or t.shape != (x.shape[1],) or len(x) == 0:
        raise ValueError("samples/truth must have shapes (L,D) and (D,)")
    lower = (x < t[None, :]).sum(axis=0, dtype=np.int64)
    equal = (x == t[None, :]).sum(axis=0, dtype=np.int64)
    # If the truth ties e posterior draws, its exchangeable location is any
    # integer from lower through lower+e, inclusive.
    tie_offset = np.floor(rng.random(len(t)) * (equal + 1)).astype(np.int64)
    return (lower + tie_offset + rng.random(len(t))) / (len(x) + 1.0)


def summarize_ranks(ranks: np.ndarray, names: list[str], bins=10) -> dict:
    if ranks.ndim != 2 or ranks.shape[1] != len(names):
        raise ValueError("rank matrix/name dimensions differ")
    if not np.isfinite(ranks).all() or np.any((ranks < 0) | (ranks > 1)):
        raise ValueError("randomized ranks must be finite and in [0,1]")
    # Pearson's chi-square approximation needs expected cell counts around 5.
    bins = min(int(bins), max(2, len(ranks) // 5))
    rows = []
    for column, name in enumerate(names):
        value = ranks[:, column]
        count = np.bincount(
            np.minimum((value * bins).astype(int), bins - 1), minlength=bins)
        chi = chisquare(count)
        cvm = cramervonmises(value, "uniform")
        rows.append({
            "parameter": name,
            "coverage50": float(np.mean((value >= .25) & (value <= .75))),
            "coverage80": float(np.mean((value >= .10) & (value <= .90))),
            "coverage90": float(np.mean((value >= .05) & (value <= .95))),
            "coverage95": float(np.mean((value >= .025) & (value <= .975))),
            "mean_rank": float(value.mean()),
            "rank_histogram": count.tolist(),
            "chi_square_p": float(chi.pvalue),
            "cvm_statistic": float(cvm.statistic),
            "cvm_p": float(cvm.pvalue),
        })
    return {
        "rank_bins": bins,
        "rank_definition": ("random tie rank plus independent within-cell "
                            "jitter, divided by L+1"),
        "per_parameter": rows,
        "aggregate": {
            key: float(np.mean([row[key] for row in rows]))
            for key in ("coverage50", "coverage80", "coverage90", "coverage95")
        },
        "worst_chi_square_p": float(min(row["chi_square_p"] for row in rows)),
        "worst_cvm_p": float(min(row["cvm_p"] for row in rows)),
        "bonferroni_worst_chi_square_p": float(min(
            1.0, len(rows) * min(row["chi_square_p"] for row in rows))),
        "bonferroni_worst_cvm_p": float(min(
            1.0, len(rows) * min(row["cvm_p"] for row in rows))),
        "p_value_note": ("per-parameter p-values are descriptive; Bonferroni "
                         "fields adjust the minimum across parameters"),
    }


def _self_test():
    rng = np.random.default_rng(71)
    ranks = rng.random((4000, 3))
    result = summarize_ranks(ranks, ["a", "b", "c"])
    assert abs(result["aggregate"]["coverage90"] - .9) < .02
    assert all(sum(row["rank_histogram"]) == 4000
               for row in result["per_parameter"])
    # All posterior draws tied with truth: randomized tie position plus cell
    # jitter must still be uniform, which directly exercises the tie path.
    tie_rng = np.random.default_rng(72)
    tied = np.stack([randomized_sbc_rank(
        np.zeros((30, 1)), np.zeros(1), tie_rng)[0] for _ in range(4000)])
    assert abs(np.mean((tied >= .05) & (tied <= .95)) - .9) < .02
    print("phase11_student_ensemble_sbc self-test PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", default=[],
                        help="saved Student-t model name; repeat, >=2")
    parser.add_argument("--n-sbc", type=int, default=200)
    parser.add_argument("--n-post", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="phase11_student_ensemble_sbc.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if len(args.model) < 2 or len(set(args.model)) != len(args.model):
        raise SystemExit("provide at least two distinct --model names")
    if args.n_sbc < 20 or args.n_post < len(args.model) * 20:
        raise SystemExit("SBC requires >=20 observations and >=20 draws/member")

    setup = Setup(variant="t", load_bank=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    # Setup defaults its simulator to CPU.  Rebuild it explicitly on the
    # requested production device so both simulation and posterior evaluation
    # honour --device; simulator outputs remain CPU tensors by contract.
    setup.sim = StudentTSimulator(setup.events, device=device)
    models, checkpoints = [], []
    for name in args.model:
        path = CACHE_DIR / f"{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if int(checkpoint["hparams"]["dim"]) != setup.dim:
            raise ValueError(f"{name} is not a {setup.dim}-D Student-t NPE")
        meta = checkpoint.get("meta", {})
        if meta.get("variant") != "t":
            raise ValueError(
                f"{name} metadata do not identify the base Student-t variant")
        bounds = {int(k): tuple(v) for k, v in checkpoint["bounds"].items()}
        if bounds.get(12) != (2.0, 30.0):
            raise ValueError(f"{name} does not have the Student-t nu support")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        models.append(load_model(setup.events, name).to(device).eval())
        checkpoints.append({
            "name": name, "path": str(path),
            "sha256": digest, "meta": meta,
        })
    if len({item["sha256"] for item in checkpoints}) != len(checkpoints):
        raise ValueError("duplicate checkpoint content is not an ensemble")
    replicate_seeds = [item["meta"].get(
        "replicate_seed", item["meta"].get("seed")) for item in checkpoints]
    known_seeds = [seed for seed in replicate_seeds if seed is not None]
    if len(set(known_seeds)) != len(known_seeds):
        raise ValueError("ensemble checkpoints repeat a training replicate seed")

    # The project prior API uses the global Torch generator.  Draw theta once,
    # then use an explicitly different seed for the simulator stream below.
    torch.manual_seed(args.seed)
    theta = setup.prior.sample(args.n_sbc)
    simulator_seed = args.seed + 10_000_019
    poly, total = setup.simulate_train_cols(theta, seed=simulator_seed)
    member_ranks = np.empty((len(models), args.n_sbc, setup.dim), dtype=float)
    ensemble_ranks = np.empty((args.n_sbc, setup.dim), dtype=float)
    per_member = args.n_post // len(models)
    for observation in range(args.n_sbc):
        samples = []
        for index, model in enumerate(models):
            posterior_seed = (args.seed + 1_000_000
                              + observation * 1000 + index)
            torch.manual_seed(posterior_seed)
            with torch.no_grad():
                posterior = model.sample(
                    args.n_post, poly[observation:observation + 1].to(device),
                    total[observation:observation + 1].to(device)).cpu()
            rank_rng = np.random.default_rng(
                args.seed + 20_000_033 + observation * 1009 + index)
            member_ranks[index, observation] = randomized_sbc_rank(
                posterior.numpy(), theta[observation].numpy(), rank_rng)
            samples.append(posterior[:per_member])
        ensemble = torch.cat(samples)
        ensemble_rank_rng = np.random.default_rng(
            args.seed + 40_000_087 + observation)
        ensemble_ranks[observation] = randomized_sbc_rank(
            ensemble.numpy(), theta[observation].numpy(), ensemble_rank_rng)
        if observation % 20 == 0:
            print(f"SBC observation {observation}/{args.n_sbc}", flush=True)

    result = {
        "method": "independent-stream SBC for equal-weight Student-t NPE ensemble",
        "weights_fixed_without_observed_outcomes": True,
        "n_sbc": args.n_sbc, "n_post_per_member_metric": args.n_post,
        "ensemble_draws_per_member": per_member,
        "ensemble_total_draws": per_member * len(models),
        "theta_seed": args.seed, "simulator_seed": simulator_seed,
        "posterior_seed_formula": "seed + 1000000 + observation*1000 + member",
        "member_rank_seed_formula": (
            "seed + 20000033 + observation*1009 + member"),
        "ensemble_rank_seed_formula": "seed + 40000087 + observation",
        "rng_streams_distinct": True,
        "model_device": str(device),
        "simulator_device": str(setup.sim.device),
        "simulator_note": ("Student-t simulator rebuilt explicitly on the "
                           "requested device; each seeded call resets Torch "
                           "RNG and GRF buffers"),
        "models": checkpoints,
        "member_results": {
            args.model[index]: summarize_ranks(
                member_ranks[index], setup.param_names)
            for index in range(len(models))
        },
        "ensemble_result": summarize_ranks(ensemble_ranks, setup.param_names),
    }
    requested = Path(args.output)
    path = requested if requested.is_absolute() or requested.parent != Path(".") \
        else OUTPUT_DIR / requested
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
