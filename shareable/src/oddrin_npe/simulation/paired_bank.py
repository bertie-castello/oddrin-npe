"""Independent paired simulator draws used to train multifidelity ACE."""
import hashlib
import inspect
import time
from pathlib import Path
import torch
from ..core.config import CACHE_DIR
from .mortality import MortalitySimulator
PAIR_DIR = CACHE_DIR / "simbank_pair"
CHUNK = 512

def _theta_sha256(theta):
    a = theta.detach().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()

def _simulator_manifest(sim, events):
    """Stable provenance for cached repeated simulator draws.

    Class name alone is insufficient: range, corruption switches, aggregation
    rules, dtype, or simulator source can change while the class name and bank
    length remain the same.  Only small scalar public configuration values are
    serialized; the source hash covers implementation changes.
    """
    config = {}
    for key in ("rho", "use_legacy_interaction", "apply_mmi_threshold",
                "rule", "rest_effect", "corrupt_total"):
        if hasattr(sim, key):
            value = getattr(sim, key)
            if isinstance(value, (bool, int, float, str)) or value is None:
                config[key] = value
    source = hashlib.sha256()
    seen = set()
    for cls in type(sim).mro():
        if cls is object:
            continue
        try:
            path = Path(inspect.getfile(cls)).resolve()
        except (TypeError, OSError):
            continue
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        source.update(path.read_bytes())
    return {
        "schema": 1,
        "simulator": f"{type(sim).__module__}.{type(sim).__qualname__}",
        "config": config,
        "dtype": str(getattr(sim, "dtype", "unknown")),
        "device": str(getattr(sim, "device", "unknown")),
        "event_ids": [int(e.event_id) for e in events],
        "source_sha256": source.hexdigest(),
    }

def build_pair_bank(events, bank_theta, batch=64, seed0=90000, verbose=True,
                    sim=None, pair_dir=None):
    """Simulate a SECOND independent draw for each theta already in the main
    bank, cached chunk-aligned. Every chunk fingerprints the theta slice and
    simulator configuration; a stale same-length cache fails closed."""
    pair_dir = Path(pair_dir) if pair_dir is not None else PAIR_DIR
    pair_dir.mkdir(exist_ok=True)
    sim = sim if sim is not None else MortalitySimulator(events)
    sim_manifest = _simulator_manifest(sim, events)
    n = bank_theta.shape[0]
    files = sorted(pair_dir.glob("chunk_*.pt"))
    for k0, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        lo0 = k0 * CHUNK
        hi0 = min(lo0 + len(c["poly2"]), n)
        want = _theta_sha256(bank_theta[lo0:hi0])
        if c.get("theta_sha256") != want:
            raise ValueError(f"{f} does not match the requested theta bank; "
                             "use a fresh variant-specific pair_dir")
        if c.get("simulator_manifest") != sim_manifest:
            raise ValueError(f"{f} simulator manifest mismatch; use a fresh "
                             "variant/config-specific pair_dir")
    have = sum(len(torch.load(f, weights_only=True)["poly2"]) for f in files)
    k = have // CHUNK
    while have < n:
        t0 = time.time()
        lo, hi = k * CHUNK, min((k + 1) * CHUNK, n)
        th = bank_theta[lo:hi]
        polys, totals = [], []
        for j in range(0, th.shape[0], batch):
            out = sim.simulate(th[j:j + batch], subset="All",
                               seed=seed0 + k * 1000 + j)
            polys.append(out["poly"])
            totals.append(out["total"])
        chunk = {"poly2": torch.cat(polys), "total2": torch.cat(totals),
                 "theta_sha256": _theta_sha256(th),
                 "simulator": type(sim).__name__, "seed0": int(seed0),
                 "event_ids": [int(e.event_id) for e in events],
                 "simulator_manifest": sim_manifest}
        tmp = pair_dir / f"chunk_{k:04d}.pt.tmp"
        torch.save(chunk, tmp)
        tmp.rename(pair_dir / f"chunk_{k:04d}.pt")
        have = hi
        k += 1
        if verbose:
            rate = (hi - lo) / (time.time() - t0)
            print(f"pair bank: {have}/{n} ({rate:.1f} sims/s, "
                  f"eta {(n - have) / rate / 60:.0f} min)", flush=True)
    return have

def load_pair_bank(n=None, pair_dir=None, bank_theta=None):
    pair_dir = Path(pair_dir) if pair_dir is not None else PAIR_DIR
    files = sorted(pair_dir.glob("chunk_*.pt"))
    poly2, total2 = [], []
    for k, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        if bank_theta is not None:
            lo, hi = k * CHUNK, min((k + 1) * CHUNK, len(bank_theta))
            if c.get("theta_sha256") != _theta_sha256(bank_theta[lo:hi]):
                raise ValueError(f"theta fingerprint mismatch in {f}")
        poly2.append(c["poly2"])
        total2.append(c["total2"])
    out = {"poly2": torch.cat(poly2), "total2": torch.cat(total2)}
    if n is not None:
        out = {k: v[:n] for k, v in out.items()}
    return out
