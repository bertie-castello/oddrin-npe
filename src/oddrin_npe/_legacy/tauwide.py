"""Phase 8 -- widen the prior on tau and see whether the posterior chases it.

## The question

Every polygon-conditioned model puts tau hard against the top of its U(0, 2)
prior: npe_subnat 1.758 +- 0.198 (P(tau > 1.8) = 0.51), npe_multi_t_245k 1.925
+- 0.104 (P = 0.90). A posterior sd of 0.10 at a boundary is truncation, not a
preference -- the mode is AT the bound, so the reported mean understates how
hard it is pushing. Nothing in the project has ever refitted with the bound
moved, so two very different states of the world are still observationally
equivalent:

  (a) tau is a SPONGE. It is absorbing misspecification that has nowhere else
      to go (link-tail shape, reporting error, exposure error -- all of which
      are per-cell and can only be soaked up by the one per-cell random term).
      Then tau follows the bound: at U(0, 4) it lands near 3-4 and
      sigma*sqrt(1+tau^2) keeps growing.

  (b) tau ~= 1.8 is a GENUINE mode that U(0, 2) merely clips. Then the U(0, 4)
      posterior settles somewhere below 2.5 with interior mass on both sides,
      the total latent sd stays at its conserved ~1.0, and "railing" is a
      misdiagnosis -- the polygon data really does want a local variance share
      near 0.75, and ABC-SMC (whose tau contracts only 0.75 from a prior
      centred at 1.0, i.e. barely learned) simply cannot see it.

Distinguishing them costs one bank and one training run, which is less than
any of the structural alternatives.

## Read the result off these three numbers

- `tau_mode` (KDE mode, not the mean -- the mean is dragged down by the bound)
- `P(tau > 0.9 * tau_hi)`: mass in the top decile of the NEW prior. Under (a)
  this stays as high as P(tau > 1.8) was under U(0, 2); under (b) it collapses.
- `sd_total = sigma*sqrt(1+tau^2)`: conserved at ~0.9-1.1 across every method
  fitted so far (ABC-SMC 1.041, npe_subnat 0.990). Under (b) it stays there.
  Under (a) it inflates, which is the sponge's signature -- the model buying
  latent variance it could not previously afford.

## Cost note

tau enters only as a scale on the local field (`simulator._draw_errors`), so a
wider prior costs nothing extra per simulation and needs no GRF changes. It
does waste bank: draws with tau ~ 4 and sigma ~ 1.5 saturate the fragility
curve and kill the whole exposed population, so a larger share of the prior
predictive sits nowhere near the data. Keep the budget at 61,440 to stay
comparable with the Phase 7b rungs and read `best_val` for signs of strain.

The bank CANNOT be shared with `simbank` -- the thetas are drawn from a
different prior -- so every tau_hi builds its own.
"""
from .config import CACHE_DIR, N_PARAMS, PARAM_NAMES, UNIFORM_BOUNDS

TAU_HI_DEFAULT = 4.0
TAU_HI_BASE = UNIFORM_BOUNDS[1][1]      # 2.0, the thesis/ABC-SMC bound

# variant -> (bank stem, seed0). Seeds are disjoint from build_bank.py (1000 /
# 7000) and rhoprofile.py (41000 / 43000) so no two banks share a theta stream.
VARIANT_BANKS = {"base": ("simbank_tauhi", 51000),
                 "t": ("simbank_tauhi_t", 53000)}


def tau_tag(tau_hi: float) -> str:
    """4.0 -> '40', 2.5 -> '25'. Fixed width so names sort by bound."""
    return f"{int(round(tau_hi * 10)):02d}"


def wide_bounds(tau_hi: float = TAU_HI_DEFAULT, variant: str = "base") -> dict:
    """UNIFORM_BOUNDS with tau's upper limit moved. Every other prior is
    untouched, so the model stays nested with npe_subnat / npe_student: at
    tau_hi = 2.0 this IS the existing prior."""
    bounds = {**UNIFORM_BOUNDS, 1: (0.0, float(tau_hi))}
    if variant == "t":
        from .robust_sim import NU_MAX, NU_MIN
        bounds[N_PARAMS] = (NU_MIN, NU_MAX)
    return bounds


def prior(tau_hi: float = TAU_HI_DEFAULT, variant: str = "base"):
    from .priors import Prior
    return Prior(n_params=dim(variant), bounds=wide_bounds(tau_hi, variant))


def dim(variant: str = "base") -> int:
    return N_PARAMS + (1 if variant == "t" else 0)


def param_names(variant: str = "base"):
    return PARAM_NAMES + (["nu"] if variant == "t" else [])


def bank_dir(tau_hi: float = TAU_HI_DEFAULT, variant: str = "base"):
    stem, _ = VARIANT_BANKS[variant]
    return CACHE_DIR / f"{stem}{tau_tag(tau_hi)}"


def seed0(variant: str = "base") -> int:
    return VARIANT_BANKS[variant][1]


def model_name(tau_hi: float = TAU_HI_DEFAULT, variant: str = "base",
               seed: int = 0) -> str:
    """`npe_tauhi40`, `npe_tauhi40_t`, `npe_tauhi40_s1`."""
    name = f"npe_tauhi{tau_tag(tau_hi)}"
    if variant == "t":
        name += "_t"
    if seed:
        name += f"_s{seed}"
    return name


def parse_model_name(name: str):
    """'npe_tauhi40_t_s1' -> (tau_hi, variant, seed); None if not a Phase 8
    name. phase5_compare.py uses this to score the posterior through the right
    simulator -- the SIMULATOR is unchanged by tau_hi, but the parameter count
    is not, and a bare prefix match would push the 13-column Student-t
    posterior through the 12-parameter Gaussian one."""
    import re
    m = re.match(r"^npe_tauhi(\d{2})(_t)?(?:_s(\d+))?$", name)
    if m is None:
        return None
    return (int(m.group(1)) / 10.0,
            "t" if m.group(2) else "base",
            int(m.group(3)) if m.group(3) else 0)


def kde_mode(x, lo=None, hi=None, n_grid=1024):
    """Posterior mode by Gaussian KDE on a grid.

    The mean is the wrong summary here: when the mode sits at a bound the mean
    is pulled inward by the truncation, so a mean of 1.758 under U(0, 2) and a
    mean of 1.758 under U(0, 4) would mean completely different things. Uses a
    reflected KDE at the bounds, otherwise mass leaking past the boundary flat-
    tens the density exactly where the answer lives.
    """
    import numpy as np
    from scipy.stats import gaussian_kde
    x = np.asarray(x, dtype=float).ravel()
    lo = float(x.min()) if lo is None else float(lo)
    hi = float(x.max()) if hi is None else float(hi)
    grid = np.linspace(lo, hi, n_grid)
    k = gaussian_kde(x)
    dens = k(grid) + k(2 * lo - grid) + k(2 * hi - grid)   # reflect both ends
    return float(grid[int(np.argmax(dens))]), grid, dens
