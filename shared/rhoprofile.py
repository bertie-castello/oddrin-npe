"""Profile over the GRF range: naming, bank layout and the ladder itself.

## Why a profile and not a parameter

Phase 7 put the field's spatial scale INTO theta (the two-scale mixture weight
w) and found it unidentified: the slope of E[w|x] on the true w is 0.150 +-
0.052 for the Gaussian model and 0.003 +- 0.021 for the Student-t one, against
1.0 for full recovery. The cause is already in the Phase 4 log -- a residual is
the latent error PLUS binomial sampling noise, and mortality attenuates hardest
because the counts are tiny (median event total = 2 deaths). That noise destroys
the field's spatial SIGNATURE while leaving its AMPLITUDE visible: tau contracts
to 0.69-0.73 in the same control runs where w does not contract at all.

But "one dataset cannot pin rho" and "no rho fits better than another" are
different claims. A parameter can be unidentified WITHIN a posterior and still
discriminable ACROSS separately-fitted models by out-of-sample predictive
performance, which is what the 57 held-out events are for. So: fix rho, fit the
ordinary 12-parameter model, and compare test CRPS / big-impact bias / whether
tau rails, across the ladder

    rho_h in {0.05, 0.15, 0.40, 1.00}  degrees

against the polygon scales that motivate it -- median area-equivalent polygon
0.241 deg (~27 km), median bounding box 0.691 deg (~77 km), grid cell 0.0417 deg.

rho = 1.00 IS the thesis value, so that rung reuses the existing `simbank` and
reproduces `npe_subnat`. It is the built-in control: if `npe_rho1000` does not
land on npe_subnat's numbers, the ladder is measuring something other than rho.

Seeds do NOT vary with rho (base 1000, Student-t 7000, matching build_bank.py),
so every rung draws the SAME thetas from the prior and the comparison is paired
-- only the field differs.
"""
from .config import CACHE_DIR, RHO_H

# The ladder. 0.05 is roughly one grid cell's worth of correlation, 0.15 is
# ~0.6 of a typical polygon, 0.40 sits between the polygon and bbox scales, and
# 1.00 is the thesis value.
RHO_GRID = (0.05, 0.15, 0.40, 1.00)

# variant -> (bank stem at rho = RHO_H, seed0). base/t match build_bank.py, so
# the rho = 1 rung reuses the banks that already exist rather than rebuilding.
#
# The `magrho` variants scale the range with event magnitude (twoscale.py,
# MagRangeSimulator) -- rho_0 is then the range at the MEAN magnitude, so no
# value of it reproduces an existing bank and every rung builds its own.
VARIANT_BANKS = {"base": ("simbank", 1000), "t": ("simbank_t", 7000),
                 "magrho": ("simbank_magrho", 41000),
                 "magrho_t": ("simbank_magrho_t", 43000)}

MAG_VARIANTS = ("magrho", "magrho_t")


def rho_tag(rho: float) -> str:
    """0.15 -> '0150'. Fixed width so names sort in ladder order."""
    return f"{int(round(rho * 1000)):04d}"


def beta_tag(beta: float) -> str:
    """0.5 -> '050'."""
    return f"{int(round(beta * 100)):03d}"


def bank_dir(rho: float, variant: str = "base", beta: float | None = None):
    stem, _ = VARIANT_BANKS[variant]
    if variant in MAG_VARIANTS:
        # beta changes the simulated field for every event, so it must be part
        # of the bank identity -- two betas are not interchangeable banks.
        return CACHE_DIR / f"{stem}_r{rho_tag(rho)}b{beta_tag(beta)}"
    if abs(rho - RHO_H) < 1e-9:
        return CACHE_DIR / stem              # the existing thesis-value bank
    return CACHE_DIR / f"{stem}_rho{rho_tag(rho)}"


def seed0(variant: str = "base") -> int:
    return VARIANT_BANKS[variant][1]


def model_name(rho: float, variant: str = "base", seed: int = 0,
               beta: float | None = None) -> str:
    """`npe_rho0150`, `npe_rho0150_t`, `npe_rho0150_s1`,
    `npe_magrho0400b050`, `npe_magrho0400b050_t`.

    Seed 0 is left out so the primary ladder reads cleanly; extra seeds are
    suffixed and exist to measure the training-noise floor, which is what any
    rho-to-rho difference has to beat.
    """
    if variant in MAG_VARIANTS:
        name = f"npe_magrho{rho_tag(rho)}b{beta_tag(beta)}"
        if variant.endswith("_t"):
            name += "_t"
    else:
        name = f"npe_rho{rho_tag(rho)}"
        if variant != "base":
            name += f"_{variant}"
    if seed:
        name += f"_s{seed}"
    return name


def parse_model_name(name: str):
    """'npe_rho0150_t_s1' -> (rho, variant, seed, beta); None if not a ladder
    name. beta is None for the flat-range variants.

    phase5_compare.py uses this so a ladder posterior is scored through a
    simulator at ITS OWN range law. Prefix matching alone would silently push
    every rung through the rho = 1 flat simulator and misstate its predictive.
    """
    import re
    m = re.match(r"^npe_magrho(\d{4})b(\d{3})(_t)?(?:_s(\d+))?$", name)
    if m is not None:
        return (int(m.group(1)) / 1000.0,
                "magrho_t" if m.group(3) else "magrho",
                int(m.group(4)) if m.group(4) else 0,
                int(m.group(2)) / 100.0)
    m = re.match(r"^npe_rho(\d{4})(_t)?(?:_s(\d+))?$", name)
    if m is None:
        return None
    return (int(m.group(1)) / 1000.0,
            "t" if m.group(2) else "base",
            int(m.group(3)) if m.group(3) else 0,
            None)
