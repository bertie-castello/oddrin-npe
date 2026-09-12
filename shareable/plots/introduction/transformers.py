"""Figure: monotonic rational-quadratic spline transformer vs affine transformer.

Produces two square panels, saved separately (PDF + PNG) so that subfigure
labels can be added in LaTeX:

  transformer_maps.{pdf,png}      forward / inverse maps for both transformers
  transformer_logderiv.{pdf,png}  log-derivatives of both transformers

Conventions follow Durkan et al. (2019), Neural Spline Flows.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B = 2.0  # spline range: tau maps [-B, B] -> [-B, B]

# ----------------------------------------------------------------------------
# Rational-quadratic spline
# ----------------------------------------------------------------------------


def build_spline(unnorm_widths, unnorm_heights, interior_derivs, bound=B):
    """Return knot locations (z, z') and knot derivatives delta."""
    w = np.asarray(unnorm_widths, dtype=float)
    h = np.asarray(unnorm_heights, dtype=float)
    widths = 2 * bound * w / w.sum()
    heights = 2 * bound * h / h.sum()

    zk = np.concatenate([[-bound], -bound + np.cumsum(widths)])
    zpk = np.concatenate([[-bound], -bound + np.cumsum(heights)])
    zk[-1] = bound
    zpk[-1] = bound

    # linear tails outside [-B, B] => boundary derivatives pinned to 1
    delta = np.concatenate([[1.0], np.asarray(interior_derivs, dtype=float), [1.0]])
    return zk, zpk, delta


def rqs_forward(z, zk, zpk, delta):
    """Forward map and its derivative, identity outside [zk[0], zk[-1]]."""
    z = np.asarray(z, dtype=float)
    out = z.copy()
    deriv = np.ones_like(z)

    inside = (z >= zk[0]) & (z <= zk[-1])
    zi = z[inside]
    k = np.clip(np.searchsorted(zk, zi, side="right") - 1, 0, len(zk) - 2)

    wk = zk[k + 1] - zk[k]
    hk = zpk[k + 1] - zpk[k]
    s = hk / wk
    d0, d1 = delta[k], delta[k + 1]
    xi = (zi - zk[k]) / wk

    denom = s + (d1 + d0 - 2 * s) * xi * (1 - xi)
    out[inside] = zpk[k] + hk * (s * xi**2 + d0 * xi * (1 - xi)) / denom
    deriv[inside] = (
        s**2 * (d1 * xi**2 + 2 * s * xi * (1 - xi) + d0 * (1 - xi) ** 2) / denom**2
    )
    return out, deriv


def rqs_inverse(zp, zk, zpk, delta):
    """Inverse map, identity outside [zpk[0], zpk[-1]]."""
    zp = np.asarray(zp, dtype=float)
    out = zp.copy()

    inside = (zp >= zpk[0]) & (zp <= zpk[-1])
    y = zp[inside]
    k = np.clip(np.searchsorted(zpk, y, side="right") - 1, 0, len(zpk) - 2)

    wk = zk[k + 1] - zk[k]
    hk = zpk[k + 1] - zpk[k]
    s = hk / wk
    d0, d1 = delta[k], delta[k + 1]
    dy = y - zpk[k]

    a = hk * (s - d0) + dy * (d1 + d0 - 2 * s)
    b = hk * d0 - dy * (d1 + d0 - 2 * s)
    c = -s * dy

    xi = 2 * c / (-b - np.sqrt(b**2 - 4 * a * c))
    out[inside] = zk[k] + xi * wk
    return out


# ----------------------------------------------------------------------------
# Transformer parameters
# ----------------------------------------------------------------------------

ZK, ZPK, DELTA = build_spline(
    unnorm_widths=[1.0, 0.6, 1.4, 0.8, 1.2],
    unnorm_heights=[0.5, 1.5, 0.4, 1.8, 0.8],
    interior_derivs=[0.55, 2.2, 0.35, 2.4],
)

ALPHA, BETA = 0.35, 0.20  # affine: tau(z) = exp(ALPHA) z + BETA


def affine_forward(z):
    return np.exp(ALPHA) * np.asarray(z, dtype=float) + BETA


def affine_inverse(zp):
    return np.exp(-ALPHA) * (np.asarray(zp, dtype=float) - BETA)


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------

mpl.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 7,
        "axes.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.75",
        "legend.fancybox": False,
        "pdf.fonttype": 42,
    }
)

BLUE, RED, GREY = "#1f4ea1", "#c62828", "0.35"
DOTS = (0, (1.4, 1.6))
FIGSIZE = (3.4, 3.4)


def finish(ax):
    ax.set_aspect("auto")
    ax.set_box_aspect(1)  # square axes box
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
    ax.tick_params(which="both", top=False, right=False, length=2.5, width=0.7, pad=2)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Panel (a): forward and inverse maps
# ----------------------------------------------------------------------------

grid = np.linspace(-B, B, 2001)
spline_fwd, spline_der = rqs_forward(grid, ZK, ZPK, DELTA)
spline_inv = rqs_inverse(grid, ZK, ZPK, DELTA)

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(grid, affine_forward(grid), color=BLUE, ls=DOTS, lw=1.5, label="Affine")
ax.plot(grid, affine_inverse(grid), color=RED, ls=DOTS, lw=1.5, label="Affine inverse")
ax.plot(grid, spline_fwd, color=BLUE, lw=1.6, label="Spline")
ax.plot(grid, spline_inv, color=RED, lw=1.6, label="Spline inverse")
ax.plot(ZK, ZPK, "o", color="black", ms=3.6, zorder=5, label="Knots")
ax.plot(ZPK, ZK, "o", color="black", ms=3.6, zorder=5)

ax.set_xlim(-B, B)
ax.set_ylim(-B, B)
ax.set_xticks(np.arange(-2, 2.5, 1.0))
ax.set_yticks(np.arange(-2, 2.5, 1.0))
ax.legend(loc="upper left", borderpad=0.4, handlelength=1.7, labelspacing=0.3)
finish(ax)
save(fig, "transformer_maps")

# ----------------------------------------------------------------------------
# Panel (b): log-derivatives
# ----------------------------------------------------------------------------

log_spline = np.log(spline_der)
log_affine = np.full_like(grid, ALPHA)

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(grid, log_spline, color=GREY, lw=1.6, label="Spline")
ax.plot(grid, log_affine, color=GREY, ls=DOTS, lw=1.5, label="Affine")

lo, hi = log_spline.min(), max(log_spline.max(), ALPHA)
pad = 0.10 * (hi - lo)
ax.set_xlim(-B, B)
ax.set_ylim(lo - pad, hi + 0.26 * (hi - lo))  # headroom for the legend
ax.set_xticks(np.arange(-2, 2.5, 1.0))
ax.legend(loc="upper left", borderpad=0.4, handlelength=1.7, labelspacing=0.3)
finish(ax)
save(fig, "transformer_logderiv")

# ----------------------------------------------------------------------------
# Sanity checks
# ----------------------------------------------------------------------------

rt = rqs_inverse(rqs_forward(grid, ZK, ZPK, DELTA)[0], ZK, ZPK, DELTA)
num = np.gradient(spline_fwd, grid)
print(f"max |tau^-1(tau(z)) - z| = {np.abs(rt - grid).max():.3e}")
print(f"max |analytic - numerical derivative| = {np.abs(spline_der - num)[5:-5].max():.3e}")
print(f"monotonic: {bool(np.all(np.diff(spline_fwd) > 0))}, min derivative = {spline_der.min():.3f}")
print(f"log-derivative range: [{log_spline.min():.3f}, {log_spline.max():.3f}]")
print("saved:", ", ".join(sorted(p.name for p in OUT.glob("transformer_*"))))
