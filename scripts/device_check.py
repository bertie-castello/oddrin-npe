"""Validate and benchmark the simulator on a non-CPU device.

A GPU bank cannot be checked against a CPU bank draw-by-draw: CUDA's RNG is a
different stream, so the same seed gives different (equally valid) draws. What
must hold is that the two devices induce the same *distribution*. This script
checks that, per output dimension, at fixed theta:

  1. two-sample KS between CPU and GPU predictive samples at THETA_REF; the
     rejection rate at alpha=0.01 should sit near 1%, not near 100%;
  2. mean/sd agreement per event within Monte-Carlo error;
  3. determinism: the same device + seed reproduces itself exactly;
  4. throughput on both devices at a few batch sizes.

A dimension-wise KS on ~1200 polygons will reject a few times by chance -- the
number to watch is the *rate*, and dims with tiny counts are discrete enough
that KS is conservative there anyway.

    python scripts/device_check.py --device cuda --draws 2000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.config import THETA_REF, resolve_sim_device
from npe_oddrin.data import load_events_cached
from npe_oddrin.priors import Prior
from npe_oddrin.simulator import MortalitySimulator


def draw(sim, theta_row, n, batch, seed):
    """n predictive draws at a single theta, returned on CPU."""
    torch.manual_seed(seed)
    tot, poly = [], []
    done = 0
    while done < n:
        b = min(batch, n - done)
        out = sim.simulate(theta_row.repeat(b, 1), subset="All")
        tot.append(out["total"].cpu())
        poly.append(out["poly"].cpu())
        done += b
    return torch.cat(tot).numpy(), torch.cat(poly).numpy()


def ks_rejection_rate(a, b, alpha=0.01):
    """Column-wise two-sample KS. Returns (rejection rate, max statistic)."""
    from scipy.stats import ks_2samp
    stats, rejects = [], 0
    for j in range(a.shape[1]):
        if np.ptp(a[:, j]) == 0 and np.ptp(b[:, j]) == 0:
            continue          # both degenerate (all-zero polygon): no test
        s = ks_2samp(a[:, j], b[:, j])
        stats.append(s.statistic)
        rejects += s.pvalue < alpha
    n = max(len(stats), 1)
    return rejects / n, max(stats) if stats else 0.0, n


def benchmark(sim, prior, batches, reps=3):
    for b in batches:
        th = prior.sample(b)
        sim.simulate(th, subset="All")          # warm caches / autotune
        if sim.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            sim.simulate(prior.sample(b), subset="All")
        if sim.device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / reps
        print(f"  batch {b:5d}: {dt:7.3f} s/call  {b / dt:8.1f} sims/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda", help="device to validate against CPU")
    ap.add_argument("--draws", type=int, default=2000,
                    help="predictive draws per device for the KS test")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--bench-batches", type=int, nargs="*", default=[64, 256, 1024])
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    dev = resolve_sim_device(args.device)
    # --device cpu is the null calibration of this script: CPU vs CPU under
    # *different* seeds must also pass, and its rejection rate is the baseline
    # the GPU run should match. Run it once before renting anything.
    null_test = dev.type == "cpu"
    if null_test:
        print("[null test] comparing CPU against CPU with different seeds")

    events = load_events_cached()
    prior = Prior()
    print(f"events={len(events)}  device={dev}")
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        print(f"gpu={p.name}  vram={p.total_memory / 1e9:.1f} GB  torch={torch.__version__}")

    sim_cpu = MortalitySimulator(events, device="cpu")
    sim_gpu = MortalitySimulator(events, device=dev)

    # --- 3. determinism on each device -------------------------------------
    print("\n[determinism] same device + seed reproduces itself")
    for tag, s in ([("cpu", sim_cpu)] if null_test
                   else [("cpu", sim_cpu), (str(dev), sim_gpu)]):
        a = draw(s, THETA_REF, 64, 64, seed=11)[0]
        b = draw(s, THETA_REF, 64, 64, seed=11)[0]
        print(f"  {tag:8s} identical={np.array_equal(a, b)}")

    # --- 1/2. distributional equivalence at THETA_REF -----------------------
    print(f"\n[equivalence] {args.draws} draws at THETA_REF on each device")
    t_cpu, p_cpu = draw(sim_cpu, THETA_REF, args.draws, args.batch, seed=21)
    t_gpu, p_gpu = draw(sim_gpu, THETA_REF, args.draws, args.batch,
                        seed=22 if null_test else 21)

    for label, a, b in (("event totals", t_cpu, t_gpu), ("polygons", p_cpu, p_gpu)):
        rate, kmax, n = ks_rejection_rate(a, b)
        dmean = np.abs(a.mean(0) - b.mean(0)).max()
        dsd = np.abs(a.std(0) - b.std(0)).max()
        # MC error on a mean of `draws` samples, worst dimension
        se = (a.std(0) / np.sqrt(args.draws)).max()
        print(f"  {label:13s} n_dims={n:5d}  KS reject@1%={rate:6.3f}  "
              f"max KS={kmax:.3f}")
        print(f"  {'':13s} max|dmean|={dmean:.4f} (MC se {se:.4f})  "
              f"max|dsd|={dsd:.4f}")
        if rate > 0.05:
            print(f"  {'':13s} *** rejection rate >> 1%: devices disagree ***")

    # --- 4. throughput ------------------------------------------------------
    if not args.skip_bench:
        print("\n[benchmark] cpu")
        benchmark(sim_cpu, prior, args.bench_batches[:2])
        if not null_test:
            print(f"[benchmark] {dev}")
            benchmark(sim_gpu, prior, args.bench_batches)


if __name__ == "__main__":
    main()
