"""Load the frozen ODDRIN ABC-SMC posterior reference reproducibly.

The thesis archive stores parameters in ``Model$skeleton`` order.  Public
Python simulators use a semantic order, so the mapping lives here rather than
being repeated in evaluation scripts.  Only posterior particles are loaded;
all predictive metrics are recomputed by the current Python simulator and
the common evaluation protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .config import ABCSMC_FILE


# Python mortality order:
# sigma, tau, mu, kappa, PDens, SHDI, GNIc, Vs30, EQFreq, night, first, n*f.
# Values are zero-based columns in the R ``Model$skeleton`` particle array.
ABC_MORTALITY_PARAMETER_INDEX = (7, 6, 2, 3, 11, 12, 13, 14, 15, 17, 16, 18)
# Python joint order adds sigma_disp, sigma_bd, rho, then the displacement and
# building fragility parameters. See ODDRIN/RCode/Model.R::Model$skeleton.
ABC_JOINT_PARAMETER_INDEX = (
    7, 6, 2, 3, 11, 12, 13, 14, 15, 17, 16, 18,
    8, 9, 10, 0, 1, 4, 5,
)


def _sample_abc_particles(
    archive: Mapping[str, object], *, draws: int, seed: int,
    parameter_index: tuple[int, ...],
) -> tuple[torch.Tensor, dict]:
    """Extract and importance-resample parameters from an R archive."""
    if draws <= 0:
        raise ValueError("draws must be positive")
    missing = {"essstore", "Omega_sample_phys", "W"} - set(archive)
    if missing:
        raise ValueError(f"ABC-SMC archive is missing: {', '.join(sorted(missing))}")

    ess = np.asarray(archive["essstore"], dtype=float).reshape(-1)
    completed = np.flatnonzero(np.isfinite(ess))
    if not completed.size:
        raise ValueError("ABC-SMC archive has no completed population")
    last = int(completed[-1])

    particles = np.asarray(archive["Omega_sample_phys"], dtype=float)
    weights = np.asarray(archive["W"], dtype=float)
    if particles.ndim != 3 or particles.shape[2] <= last:
        raise ValueError("ABC-SMC particle array has an unexpected layout")
    if weights.ndim != 2 or weights.shape[1] <= last:
        raise ValueError("ABC-SMC weight array has an unexpected layout")

    population = particles[:, :, last]
    probability = weights[:, last]
    valid = np.isfinite(probability) & (probability >= 0.0)
    valid &= np.isfinite(population).all(axis=1)
    population = population[valid]
    probability = probability[valid]
    if not population.size or not np.isfinite(probability.sum()) or probability.sum() <= 0:
        raise ValueError("ABC-SMC final population has no valid positive weight")
    probability = probability / probability.sum()

    indices = np.random.default_rng(seed).choice(
        population.shape[0], size=draws, replace=True, p=probability
    )
    posterior = population[indices][:, parameter_index]
    metadata = {
        "posterior_step": last,
        "completed_steps": int(completed.size),
        "source_particles": int(population.shape[0]),
        "importance_ess": float(1.0 / np.square(probability).sum()),
        "posterior_draws": int(draws),
        "posterior_seed": int(seed),
        "parameter_index": list(parameter_index),
    }
    return torch.tensor(posterior, dtype=torch.float32), metadata


def _sample_abc_mortality_particles(
    archive: Mapping[str, object], *, draws: int, seed: int
) -> tuple[torch.Tensor, dict]:
    """Compatibility wrapper for tests and the mortality-only evaluator."""
    return _sample_abc_particles(
        archive, draws=draws, seed=seed,
        parameter_index=ABC_MORTALITY_PARAMETER_INDEX,
    )


def load_abc_smc_mortality_posterior(
    *, path: str | Path | None = None, draws: int = 1000, seed: int = 0
) -> tuple[torch.Tensor, dict]:
    """Read the frozen R archive and return mortality parameters in Python order."""
    source = Path(path) if path is not None else ABCSMC_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"ABC-SMC reference archive not found: {source}. Set ODDRIN_ABCSMC_FILE "
            "or restore data/reference/abc_smc_reference.rds."
        )
    import rdata

    archive = rdata.conversion.convert(rdata.parser.parse_file(str(source)))
    posterior, metadata = _sample_abc_mortality_particles(
        archive, draws=draws, seed=seed
    )
    metadata["source"] = str(source.resolve())
    return posterior, metadata


def load_abc_smc_joint_posterior(
    *, path: str | Path | None = None, draws: int = 1000, seed: int = 0
) -> tuple[torch.Tensor, dict]:
    """Return all 19 ABC-SMC parameters in the public joint-model order."""
    source = Path(path) if path is not None else ABCSMC_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"ABC-SMC reference archive not found: {source}. Set ODDRIN_ABCSMC_FILE "
            "or restore data/reference/abc_smc_reference.rds."
        )
    import rdata

    archive = rdata.conversion.convert(rdata.parser.parse_file(str(source)))
    posterior, metadata = _sample_abc_particles(
        archive, draws=draws, seed=seed,
        parameter_index=ABC_JOINT_PARAMETER_INDEX,
    )
    metadata["source"] = str(source.resolve())
    return posterior, metadata
