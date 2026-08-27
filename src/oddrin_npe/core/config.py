"""Central configuration for paths, devices, and model constants.

Every path has a portable project-relative default and an environment-variable
override.  This keeps the same checkout runnable on a laptop, a shared server,
or a CUDA pod without editing source files.
"""
import os
from pathlib import Path

import torch

# --- Paths -----------------------------------------------------------------
def _discover_project_root(start: Path) -> Path:
    """Find a source checkout without assuming a machine-specific location.

    Installed wheels do not contain the repository's data and output trees, so
    they default to the caller's working directory unless
    ``ODDRIN_PROJECT_ROOT`` is set. Editable installs discover ``pyproject.toml``
    by walking upwards from this file.
    """
    for candidate in (start, *start.parents):
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file() and (candidate / "configs" / "models.json").is_file():
            return candidate
    return Path.cwd()


def _path_from_env(name: str, default: Path) -> Path:
    """Return an absolute path from ``name`` or a project-relative default."""
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


# ``ODDRIN_PROJECT_ROOT`` is useful on schedulers that stage code and artifacts
# separately.  By default it is simply the directory containing this project.
PROJECT_ROOT = _path_from_env(
    "ODDRIN_PROJECT_ROOT", _discover_project_root(Path(__file__).resolve().parent))
NPE_DIR = PROJECT_ROOT  # backwards-compatible name used by frozen scripts

DATA_DIR = _path_from_env(
    "ODDRIN_DATA_DIR", PROJECT_ROOT / "data" / "processed" / "oddrin")
ARTIFACT_DIR = _path_from_env(
    "ODDRIN_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")
CACHE_DIR = _path_from_env(
    "ODDRIN_CACHE_DIR", ARTIFACT_DIR / "cache" / "local")
OUTPUT_DIR = _path_from_env(
    "ODDRIN_OUTPUT_DIR", PROJECT_ROOT / "outputs")
LEGACY_OUTPUT_DIR = _path_from_env(
    "ODDRIN_LEGACY_OUTPUT_DIR", OUTPUT_DIR / "legacy")
MODEL_OUTPUT_DIR = _path_from_env(
    "ODDRIN_MODEL_OUTPUT_DIR", OUTPUT_DIR / "models")
COMPARISON_DIR = _path_from_env(
    "ODDRIN_COMPARISON_DIR", OUTPUT_DIR / "comparison")
ABCSMC_FILE = _path_from_env(
    "ODDRIN_ABCSMC_FILE", PROJECT_ROOT / "data" / "reference" /
    "abc_smc_reference.rds")

for _directory in (
    CACHE_DIR,
    OUTPUT_DIR,
    LEGACY_OUTPUT_DIR,
    MODEL_OUTPUT_DIR,
    COMPARISON_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# --- Compute device ----------------------------------------------------------
# The simulator defaults to CPU so existing banks stay bit-reproducible; opt in
# to the GPU per call, or globally with ODDRIN_SIM_DEVICE=cuda.
#
# MPS is deliberately NOT supported for simulation: torch 2.13 implements
# neither aten::binomial nor aten::poisson on Metal, and both are core to the
# observation model. (Flow *training* still uses MPS -- see npe.py.)
SIM_DEVICE_ENV = "ODDRIN_SIM_DEVICE"


def resolve_sim_device(spec=None) -> torch.device:
    """Resolve a simulator device from an explicit spec, then the env var,
    then CPU. 'auto' picks CUDA when present."""
    spec = spec or os.environ.get(SIM_DEVICE_ENV) or "cpu"
    spec = str(spec)
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(spec)
    if dev.type == "mps":
        raise ValueError(
            "MPS cannot run the ODDRIN simulator: torch implements neither "
            "aten::binomial nor aten::poisson on Metal. Use 'cpu' locally or "
            "'cuda' on a GPU host.")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is False")
    return dev


# Training has no such restriction -- flows use only ordinary autograd ops, so
# MPS is fine. Preference order CUDA > MPS > CPU, overridable for debugging.
TRAIN_DEVICE_ENV = "ODDRIN_TRAIN_DEVICE"


def resolve_train_device(spec=None) -> torch.device:
    """Device for flow/network training: explicit spec, then the env var, then
    the best available (CUDA > MPS > CPU)."""
    spec = spec or os.environ.get(TRAIN_DEVICE_ENV)
    if spec:
        return torch.device(str(spec))
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- Model constants ---------------------------------------------------------
RHO_H = 1.0            # GRF range (degrees), thesis value; old code wrongly used 0.5 (sbi_subnational_approx.py:219)
CELL_RES = 2.5 / 60.0  # 2.5 arcmin grid resolution in degrees
MMI_THRESHOLD = 4.3    # damage indicator 1[I_ij >= 4.3]
LOG_OFFSET = 10.0      # observations compared on log(y + 10) scale

# --- Parameters (order matches the existing scripts' theta[0..11]) ----------
PARAM_NAMES = [
    "sigma",    # event-wide error sd,        U(0.2, 1.5)
    "tau",      # local error scale (xi = tau*sigma*Z), U(0, 2)
    "mu",       # fragility location,          U(9.5, 13.5)
    "kappa",    # fragility scale,             U(0.25, 2)
    "b_PDens", "b_SHDI", "b_GNIc", "b_Vs30", "b_EQFreq",   # Laplace(0, 0.2)
    "b_night", "b_firsthaz", "b_night_x_firsthaz",         # Laplace(0, 0.2)
]
N_PARAMS = len(PARAM_NAMES)

UNIFORM_BOUNDS = {  # index -> (low, high) for the 4 uniform parameters
    0: (0.2, 1.5),
    1: (0.0, 2.0),
    2: (9.5, 13.5),
    3: (0.25, 2.0),
}
LAPLACE_SCALE = 0.2  # for the 8 beta parameters

# theta used by the original sbi scripts to sanity-check the simulator
THETA_REF = torch.tensor([
    0.56174574, 0.332503, 10.8597, 1.25648,
    0.05457294, -0.24191315, 0.0, 0.98835730,
    -0.63251714, 0.20626769, 0.19910907, 0.0,
])

# --- Multivariate model (Phase 4): ODDRIN's full 19-parameter joint model ----
# The first 12 columns are EXACTLY the mortality parameters above, so
# theta[:, :12] keeps its meaning and every univariate variant/plot carries
# over. The 7 new columns are the displacement and building channels.
#
# Mapping to ODDRIN's Model$skeleton (Model.R:62-69):
#   mu/kappa            = Lambda2 (mortality)
#   mu_disp/kappa_disp  = Lambda1 -- the MORT+DISP ("affected") curve, not a
#                         standalone displacement curve
#   mu_bd/kappa_bd      = Lambda3 (buildings)
#   sigma/sigma_disp/sigma_bd = eps$hazard_{mort,disp,bd}
#   tau                 = eps$local  (shared by all three channels)
#   rho                 = eps$hazard_cor, the single equicorrelation of the
#                         3x3 error correlation matrix R (event AND field)
MULTI_PARAM_NAMES = PARAM_NAMES + [
    "sigma_disp",   # U(0.2, 1.5)
    "sigma_bd",     # U(0.2, 1.5)
    "rho",          # U(0, 1)     error correlation across impacts
    "mu_disp",      # U(6.5, 10.5)
    "kappa_disp",   # U(0.25, 2)
    "mu_bd",        # U(6.5, 10)
    "kappa_bd",     # U(0.25, 3)
]
N_PARAMS_MULTI = len(MULTI_PARAM_NAMES)

MULTI_UNIFORM_BOUNDS = {
    **UNIFORM_BOUNDS,
    12: (0.2, 1.5), 13: (0.2, 1.5), 14: (0.0, 1.0),
    15: (6.5, 10.5), 16: (0.25, 2.0), 17: (6.5, 10.0), 18: (0.25, 3.0),
}

# theta_ref extended with the non-mortality channels at the ABC-SMC weighted
# posterior means -- these are the EXACT values scripts/phase0_r_crossval.R
# passed to the R simulator, so the saved outputs/r_crossval/*.csv (which hold
# displacement totals as well as mortality) validate the new channels directly.
# (Its Lambda3 kappa 1.515 differs marginally from the ABC mean 1.528; keeping
# the R run's value is what makes the cross-check exact.)
THETA_REF_MULTI = torch.cat([THETA_REF, torch.tensor([
    1.096,    # sigma_disp
    0.939,    # sigma_bd
    0.644,    # rho
    8.572,    # mu_disp    (Lambda1 nu)
    1.385,    # kappa_disp (Lambda1 kappa)
    8.230,    # mu_bd      (Lambda3 nu)
    1.515,    # kappa_bd   (Lambda3 kappa)
])])

# Student-t multivariate: the 19 above + nu, shared by both error blocks and
# by all three impacts (the t-copula construction -- see multisim.py).
MULTI_T_PARAM_NAMES = MULTI_PARAM_NAMES + ["nu"]
N_PARAMS_MULTI_T = len(MULTI_T_PARAM_NAMES)
MULTI_T_UNIFORM_BOUNDS = {**MULTI_UNIFORM_BOUNDS, 19: (2.0, 30.0)}
# nu = 18.6 is the univariate npe_student posterior mean
THETA_REF_MULTI_T = torch.cat([THETA_REF_MULTI, torch.tensor([18.6])])

# Model modification: one marginal Student-t tail index per impact.  Unlike
# the common-nu t-copula above, this deliberately allows mortality,
# displacement, and building damage to express different tail weights.
MULTI_IMPACT_T_PARAM_NAMES = MULTI_PARAM_NAMES + [
    "nu_mortality", "nu_displacement", "nu_building_damage",
]
N_PARAMS_MULTI_IMPACT_T = len(MULTI_IMPACT_T_PARAM_NAMES)
MULTI_IMPACT_T_UNIFORM_BOUNDS = {
    **MULTI_UNIFORM_BOUNDS,
    19: (2.0, 30.0), 20: (2.0, 30.0), 21: (2.0, 30.0),
}

# Saved baseline sample files (written as parquet despite the .pt names)
BASELINE_FILES = {
    "total_posterior": DATA_DIR / "posterior_samples_2025-09-04_05-32-49.pt",
    "total_predictive": DATA_DIR / "predictive_samples_2025-09-04_05-32-49.pt",
    "total_y": DATA_DIR / "y_all_ordered",
    "subnat_posterior": DATA_DIR / "posterior_samples_subnat_2025-08-19_06-20-31.pt",
    "subnat_predictive": DATA_DIR / "predictive_samples_subnat_2025-08-19_06-20-31.pt",
    "subnat_y": DATA_DIR / "y_all_ordered_subnat",
}
