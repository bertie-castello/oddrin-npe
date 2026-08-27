"""Build a simulation bank, optionally on a GPU.

The bank is the expensive artefact (~83% of its cost is torch.randn + fft2 +
binomial), so this is the piece worth moving to CUDA:

    python scripts/build_bank.py --variant base --target 61440 --device cuda

Variant seeds/bank dirs match the phase scripts, so a CPU rebuild reproduces
the existing banks exactly. A CUDA rebuild does NOT: CUDA's RNG is a different
stream from the CPU's for the same seed, so a GPU bank is statistically
equivalent but not bit-identical. Do not mix devices within one bank_dir.

Every phase script also honours ODDRIN_SIM_DEVICE=cuda, so the rest of the
pipeline can be moved to the GPU without touching any of them.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, resolve_sim_device
from npe_oddrin.data import load_events_cached, load_multi_impacts_cached
from npe_oddrin.latentpoly import (LatentPolyPrior, LatentPolySimulator,
                                   LatentPolyStudentTSimulator,
                                   LatentPolyTPrior)
from npe_oddrin.multisim import (MultiImpactSimulator,
                                 MultiImpactTailStudentTSimulator,
                                 MultiStudentTSimulator)
from npe_oddrin.priors import MultiImpactTPrior, MultiPrior, MultiTPrior, Prior
from npe_oddrin.robust_sim import (ExtraParamPrior, MagStudentTPrior,
                                   MagStudentTSimulator, MagXSimulator,
                                   PooledScaleSimulator, RobitSimulator,
                                   SkewTPrior, SkewTSimulator, StudentTPrior,
                                   StudentTSimulator)
from npe_oddrin.simulator import MortalitySimulator
from npe_oddrin.twoscale import (RHO_SHORT, TwoScalePrior, TwoScaleSimulator,
                                 TwoScaleStudentTSimulator, TwoScaleTPrior)
from npe_oddrin.twoscale import bank_dir as twoscale_bank_dir
from npe_oddrin.zipoly import ZeroInflatedPolyPrior, ZeroInflatedPolySimulator


def _cls(C):
    """Simulators taking (events, device=...) -- i.e. all the mortality ones."""
    return lambda events, device, **kw: C(events, device=device, **kw)


def _multi(events, device):
    return MultiImpactSimulator(events, load_multi_impacts_cached(events),
                                device=device)


def _multi_t(events, device):
    return MultiStudentTSimulator(events, load_multi_impacts_cached(events),
                                  device=device)


def _multi_t_impact_tails(events, device):
    return MultiImpactTailStudentTSimulator(
        events, load_multi_impacts_cached(events), device=device,
    )


# variant -> (simulator factory, prior factory, bank subdirectory, seed0)
VARIANTS = {
    "base":  (_cls(MortalitySimulator),   Prior,                         "simbank",        1000),
    "t":     (_cls(StudentTSimulator),    StudentTPrior,                 "simbank_t",      7000),
    "skt":   (_cls(SkewTSimulator),       SkewTPrior,                    "simbank_skt",    9000),
    "mag":   (_cls(MagStudentTSimulator), MagStudentTPrior,              "simbank_mag",   11000),
    # The structural variants share ExtraParamPrior with different hyperparams.
    # These fixed seeds are also used by legacy/phase2_structural.py.
    "magx":  (_cls(MagXSimulator),
              lambda: ExtraParamPrior("laplace", 0.0, 0.2), "simbank_magx", 13100),
    "robit": (_cls(RobitSimulator),
              lambda: ExtraParamPrior("uniform", 2.0, 30.0), "simbank_robit", 13200),
    "pool":  (_cls(PooledScaleSimulator),
              lambda: ExtraParamPrior("laplace", 0.0, 0.2), "simbank_pool", 13300),
    # Phase 4: the 19-parameter joint model. Three correlated GRFs per event
    # instead of one, so both runtime and the FFT working set are ~3x the
    # mortality variants -- use --batch 256-512 on a GPU rather than 1024.
    # Chunks are also ~2.5x larger on disk (poly D=2956, total (E,3)).
    "multi": (_multi,                     MultiPrior,                    "simbank_multi", 21000),
    "multi_t": (_multi_t,                 MultiTPrior,                 "simbank_multi_t", 23000),
    "multi_t_impact_tails": (
        _multi_t_impact_tails, MultiImpactTPrior,
        "simbank_multi_t_impact_tails", 25000,
    ),
    # Phase 7: two-scale local field (12 base + w, and + nu + w). Two GRF draws
    # per event instead of one, but the short-range embedding is much smaller
    # than the rho=1 one, so it costs ~1.5x rather than 2x -- --batch 1024 is
    # still fine. The bank directory depends on --rho-short (see main()).
    "twoscale":   (_cls(TwoScaleSimulator),         TwoScalePrior,
                   "simbank_twoscale",   31000),
    "twoscale_t": (_cls(TwoScaleStudentTSimulator), TwoScaleTPrior,
                   "simbank_twoscale_t", 33000),
    # Phase 10: additive polygon random effect on the latent damage (12 base
    # + s_p, and + nu + s_p). Cost per sim is the base variant's plus one
    # (B, n_poly) draw and a (B, J) gather -- negligible next to the FFT, so
    # --batch 1024 as usual. Unlike polyerr this CANNOT be applied post hoc:
    # the effect enters before the fragility link.
    "latentpoly":   (_cls(LatentPolySimulator),         LatentPolyPrior,
                     "simbank_latentpoly",   41000),
    "latentpoly_t": (_cls(LatentPolyStudentTSimulator), LatentPolyTPrior,
                     "simbank_latentpoly_t", 43000),
    # Phase 13: size-dependent polygon zero-inflation (12 base + pi + lam).
    # A REPORTING channel downstream of the base simulator, so the extra cost
    # is one (B, P) uniform -- nothing next to the FFT. Unlike phase 12's
    # post-hoc version, pi/lam are inferred jointly, so sigma/tau can
    # re-allocate instead of absorbing the missing zeros.
    "zipoly": (lambda events, device, **kw: ZeroInflatedPolySimulator(
                   events, base=MortalitySimulator(events, device=device), n_base=12),
               ZeroInflatedPolyPrior, "simbank_zipoly", 51000),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(VARIANTS), default="base")
    ap.add_argument("--target", type=int, default=61440,
                    help="total sims to grow the bank to (resumable)")
    ap.add_argument("--batch", type=int, default=64,
                    help="thetas per simulate() call; raise on a GPU (512-2048) "
                         "until VRAM or the largest event's FFT buffer binds")
    ap.add_argument("--device", default=None,
                    help="cpu | cuda | cuda:N | auto (default: $ODDRIN_SIM_DEVICE, else cpu)")
    ap.add_argument("--bank-dir", default=None, help="override the bank directory")
    ap.add_argument("--rho-short", type=float, default=RHO_SHORT,
                    help="two-scale variants only: short GRF range in degrees "
                         f"(default {RHO_SHORT}). A non-default value gets its "
                         "own bank directory -- a bank is only valid for the "
                         "range it was simulated at.")
    args = ap.parse_args()

    sim_factory, prior_factory, bank_name, seed0 = VARIANTS[args.variant]
    device = resolve_sim_device(args.device)
    bank_dir = args.bank_dir or (CACHE_DIR / bank_name)

    events = load_events_cached()
    kw = {}
    if args.variant.startswith("twoscale"):
        kw["rho_short"] = args.rho_short
        if args.bank_dir is None:
            bank_dir = twoscale_bank_dir(args.rho_short,
                                         student_t=args.variant.endswith("_t"))
    sim = sim_factory(events, device, **kw)
    prior = prior_factory()

    print(f"variant={args.variant} device={device} batch={args.batch} "
          f"target={args.target}", flush=True)
    print(f"bank_dir={bank_dir} (currently {simbank.size_of(bank_dir)} sims)",
          flush=True)

    t0 = time.time()
    n = simbank.build(args.target, events, batch=args.batch, sim=sim,
                      prior=prior, bank_dir=bank_dir, seed0=seed0)
    dt = time.time() - t0
    print(f"bank at {n} sims; this run took {dt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
