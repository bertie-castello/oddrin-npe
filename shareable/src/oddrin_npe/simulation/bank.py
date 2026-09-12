"""Simulation bank: (theta, x) pairs from the prior, cached to disk in chunks.

One bank is shared by Phase 1 diagnostics and Phase 2 NPE training.
Chunks are torch files cache/simbank/chunk_XXXX.pt each holding
{'theta': (n,12), 'total': (n,E), 'poly': (n,sumP)} on the log(y+10) scale,
simulated over ALL 170 events (train/test columns are selected downstream).
Chunks are always written as CPU tensors, whatever device produced them.

Pass device='cuda' (or set ODDRIN_SIM_DEVICE) to build on a GPU. Note that a
GPU-built bank is statistically equivalent to a CPU-built one but NOT
bit-identical: CUDA's RNG is a different stream from the CPU's for the same
seed. Keep banks device-homogeneous and record which device built them.
"""
import time
from pathlib import Path

import torch

from ..core.config import CACHE_DIR
from ..core.priors import Prior
from .mortality import MortalitySimulator

BANK_DIR = CACHE_DIR / "simbank"
BANK_DIR.mkdir(exist_ok=True)
CHUNK = 512


def build(n_target: int, events, batch: int = 64, verbose: bool = True,
          seed0: int = 1000, sim=None, prior=None, bank_dir=None, device=None):
    """Grow the bank to at least n_target simulations (resumable).
    Pass sim/prior/bank_dir for alternative simulator variants; `device` is
    only used when constructing the default simulator."""
    sim = sim if sim is not None else MortalitySimulator(events, device=device)
    prior = prior if prior is not None else Prior()
    bank_dir = Path(bank_dir) if bank_dir is not None else BANK_DIR
    bank_dir.mkdir(exist_ok=True)
    existing = sorted(bank_dir.glob("chunk_*.pt"))
    n_have = len(existing) * CHUNK
    k = len(existing)
    # One pass produces a whole number of CHUNK-sized files, so `batch` (a
    # throughput knob) is independent of CHUNK (the on-disk format). batch <=
    # CHUNK keeps the historical one-chunk-per-pass behaviour, so a CPU rebuild
    # still reproduces banks built before this was generalised.
    n_pass = max(CHUNK, (batch // CHUNK) * CHUNK)
    while n_have < n_target:
        t0 = time.time()
        torch.manual_seed(seed0 + k)  # distinct, reproducible randomness per pass
        thetas, totals, polys = [], [], []
        done = 0
        while done < n_pass:
            b = min(batch, n_pass - done)
            th = prior.sample(b)
            out = sim.simulate(th, subset="All")   # always CPU, see simulator
            thetas.append(th.cpu())
            totals.append(out["total"])
            polys.append(out["poly"])
            done += b
        full = {
            "theta": torch.cat(thetas),
            "total": torch.cat(totals),
            "poly": torch.cat(polys),
        }
        for i in range(n_pass // CHUNK):
            sl = slice(i * CHUNK, (i + 1) * CHUNK)
            tmp = bank_dir / f"chunk_{k:04d}.pt.tmp"
            torch.save({key: v[sl] for key, v in full.items()}, tmp)
            tmp.rename(bank_dir / f"chunk_{k:04d}.pt")
            n_have += CHUNK
            k += 1
        if verbose:
            rate = n_pass / (time.time() - t0)
            eta = (n_target - n_have) / rate / 60
            print(f"bank: {n_have}/{n_target} ({rate:.1f} sims/s, eta {eta:.0f} min)",
                  flush=True)
    return n_have


def load(max_sims: int | None = None, bank_dir=None):
    """Load the whole bank -> dict of stacked tensors."""
    bank_dir = Path(bank_dir) if bank_dir is not None else BANK_DIR
    files = sorted(bank_dir.glob("chunk_*.pt"))
    if max_sims is not None:
        files = files[: (max_sims + CHUNK - 1) // CHUNK]
    thetas, totals, polys = [], [], []
    for f in files:
        c = torch.load(f, weights_only=True)
        thetas.append(c["theta"])
        totals.append(c["total"])
        polys.append(c["poly"])
    out = {"theta": torch.cat(thetas), "total": torch.cat(totals),
           "poly": torch.cat(polys)}
    if max_sims is not None:
        out = {k: v[:max_sims] for k, v in out.items()}
    return out


def size() -> int:
    return size_of(BANK_DIR)


def size_of(bank_dir) -> int:
    """Number of sims currently in an arbitrary bank directory."""
    bank_dir = Path(bank_dir)
    if not bank_dir.exists():
        return 0
    return len(list(bank_dir.glob("chunk_*.pt"))) * CHUNK
