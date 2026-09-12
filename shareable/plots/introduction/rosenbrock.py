"""Render Chapter 2 Rosenbrock comparisons from fitted affine/spline flows.

Train new weights with ``python -m models.train_rosenbrock``. Use --checkpoint
and --output-dir here to visualize new fits separately from report evidence.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/rosenbrock/flows.pt')
parser.add_argument('--output-dir', type=Path, default=ROOT/'figures')
parser.add_argument('--table-dir', type=Path, default=ROOT/'tables')
args = parser.parse_args()
OUT = args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
args.table_dir.mkdir(parents=True, exist_ok=True)
CACHE = args.checkpoint
sys.path.insert(0, str(ROOT))
from examples import rosenbrock_flow as rs

torch.set_num_threads(min(4, torch.get_num_threads()))

# ----------------------------------------------------------------------------
# Experiment configuration
# ----------------------------------------------------------------------------

from examples.rosenbrock_study import CONFIGS, SEEDS
X_PANELS = (-1.0, 1.5, 2.5, 4.0)
X_SWEEP = np.linspace(-2.0, 5.0, 29)
X_HARD = 4.0
BIFURCATION = 0.625
GRID_LIM, GRID_N = 5.0, 400

# Fitted and tabulated, but kept out of both figures: L=4 and L=8 are visually
# indistinguishable in the contour panels and overplot each other in the
# curves, so the figures show the two ends of the affine plateau and the table
# carries the full sweep.
HIDDEN = {"Affine, $L=4$"}

# ----------------------------------------------------------------------------
# Styling (matches plot_transformers.py)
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
HPD = (0.99, 0.90, 0.50)              # contour levels, as enclosed probability
BANDS = ["#dce6f5", "#9fbbe4", "#4b7ec6"]


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def finish(ax):
    ax.set_box_aspect(1)
    ax.tick_params(which="both", top=False, right=False, length=2.5, width=0.7, pad=2)


# ----------------------------------------------------------------------------
# Densities on the quadrature grid
# ----------------------------------------------------------------------------

_g = torch.linspace(-GRID_LIM, GRID_LIM, GRID_N)
T1, T2 = torch.meshgrid(_g, _g, indexing="ij")
TH = torch.stack([T1.ravel(), T2.ravel()], -1)
CELL = ((_g[1] - _g[0]).item()) ** 2
_N01 = torch.distributions.Normal(0.0, 1.0)


def true_log_post(xo):
    """log p(theta | x_o) on the grid, normalised over the grid."""
    lp = (
        _N01.log_prob(TH).sum(-1)
        + torch.distributions.Normal(TH[:, 0] + TH[:, 1] ** 2, 0.5)
        .log_prob(torch.tensor(float(xo)))
    )
    return lp - torch.logsumexp(lp, 0) - math.log(CELL)


def flow_log_post(flow, xo, x_m, x_s):
    xo_n = (torch.tensor([[float(xo)]]) - x_m) / x_s
    with torch.no_grad():
        return flow.log_prob(TH, xo_n.expand(len(TH), -1))


def kl(lp, lq):
    """KL(p || q) by quadrature -- exact up to the grid, not a Monte Carlo estimate."""
    return ((lp.exp() * CELL) * (lp - lq)).sum().item()


def hpd_levels(dens, probs=HPD):
    """Density levels enclosing the given probability mass, strictly increasing."""
    flat = np.sort(dens.ravel())[::-1]
    cum = np.cumsum(flat) * CELL
    lv = sorted(float(flat[min(np.searchsorted(cum, p), len(flat) - 1)]) for p in probs)
    for i in range(1, len(lv)):                     # de-duplicate ties
        lv[i] = max(lv[i], lv[i - 1] * (1 + 1e-9) + 1e-15)
    return lv


# ----------------------------------------------------------------------------
# Train (cached as weights, so the figures can be re-rendered cheaply)
# ----------------------------------------------------------------------------


if not CACHE.is_file():
    raise FileNotFoundError(f"Missing {CACHE}; run python -m models.train_rosenbrock")
cache = torch.load(CACHE, weights_only=False, map_location="cpu")
SEEDS = tuple(cache.get("seeds", SEEDS))

x_m, x_s = cache["x_m"], cache["x_s"]


def build(label, seed_idx):
    _, coupling, L, _ = next(c for c in CONFIGS if c[0] == label)
    flow = rs.Flow(coupling=coupling, n_layers=L)
    flow.load_state_dict(cache["weights"][label][seed_idx])
    flow.eval()
    return flow


# ----------------------------------------------------------------------------
# Evaluate: dense KL sweep, plus the panel densities
# ----------------------------------------------------------------------------

x_all = sorted(set(X_SWEEP.tolist()) | set(X_PANELS) | {X_HARD})
log_p = {xo: true_log_post(xo) for xo in x_all}

kls = {}                      # label -> (seeds, x_all)
per_seed_lq = {}              # label -> [ {xo: log q} ]
for label, *_ in CONFIGS:
    rows, keep = [], []
    for i, _ in enumerate(SEEDS):
        flow = build(label, i)
        lq = {xo: flow_log_post(flow, xo, x_m, x_s) for xo in x_all}
        rows.append([kl(log_p[xo], lq[xo]) for xo in x_all])
        keep.append({xo: lq[xo] for xo in X_PANELS})
    kls[label] = np.array(rows)
    per_seed_lq[label] = keep
    print(f"  evaluated {label}", flush=True)

x_all = np.array(x_all)
params = {lab: sum(p.numel() for p in build(lab, 0).parameters()) for lab, *_ in CONFIGS}
nll = {lab: float(np.mean(cache["nll"][lab])) for lab, *_ in CONFIGS}


def kl_at(label, xo):
    return kls[label][:, int(np.argmin(np.abs(x_all - xo)))]


# The contour panels show one fit, so which one is chosen has to be a rule
# rather than a draw: take the seed whose divergence at the hardest
# conditioning value is the median of the three.
PANEL_SEED = {lab: int(np.argsort(kl_at(lab, X_HARD))[len(SEEDS) // 2])
              for lab, *_ in CONFIGS}
panel_log_q = {lab: per_seed_lq[lab][PANEL_SEED[lab]] for lab, *_ in CONFIGS}
print("  panel seeds: " + ", ".join(f"{l}={SEEDS[i]}" for l, i in PANEL_SEED.items()))


# ----------------------------------------------------------------------------
# Figure 1: contour grid, one window per column
# ----------------------------------------------------------------------------

rows = [("Truth", None)] + [(lab, lab) for lab, _, _, show in CONFIGS
                            if show and lab not in HIDDEN]
nr, nc = len(rows), len(X_PANELS)
fig, axes = plt.subplots(nr, nc, figsize=(1.62 * nc, 1.62 * nr),
                         sharex="col", sharey="col")

t1, t2 = T1.numpy(), T2.numpy()

for j, xo in enumerate(X_PANELS):
    p = log_p[xo].exp().reshape(GRID_N, GRID_N).numpy()
    levels = hpd_levels(p)

    # frame each column on the truth's 99% HPD region, kept square
    m1, m2 = np.where(p >= levels[0])
    c1, c2 = t1[m1, m2], t2[m1, m2]
    span = 1.16 * max(c1.max() - c1.min(), c2.max() - c2.min()) / 2
    mid1, mid2 = (c1.max() + c1.min()) / 2, (c2.max() + c2.min()) / 2

    for i, (row_label, key) in enumerate(rows):
        ax = axes[i, j]
        q = p if key is None else \
            panel_log_q[key][xo].exp().reshape(GRID_N, GRID_N).numpy()

        # the flow can sit entirely below the truth's innermost level, so the
        # closing level has to dominate both surfaces to stay increasing
        top = max(float(q.max()), levels[-1]) * (1 + 1e-6) + 1e-15
        ax.contourf(t1, t2, q, levels=levels + [top], colors=BANDS, antialiased=True)
        ax.contour(t1, t2, p, levels=levels, colors="k", linewidths=0.6)

        if key is not None:
            k = kl(log_p[xo], panel_log_q[key][xo])
            ax.text(0.05, 0.95, f"KL $= {k:.3f}$", transform=ax.transAxes,
                    va="top", ha="left", fontsize=6.2,
                    bbox=dict(fc="white", ec="0.75", lw=0.5, pad=1.6))

        ax.set_xlim(mid1 - span, mid1 + span)
        ax.set_ylim(mid2 - span, mid2 + span)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        finish(ax)
        if i == 0:
            ax.set_title(fr"$x_o = {xo:g}$", pad=4)
        if j == 0:
            ax.set_ylabel(r"$\theta_2$", labelpad=1)
            ax.text(-0.40, 0.5, row_label, transform=ax.transAxes, rotation=90,
                    va="center", ha="center", fontsize=7.6)
        if i == nr - 1:
            ax.set_xlabel(r"$\theta_1$", labelpad=1)

# The fill is the *approximation* sliced at the *truth's* level values, so a
# perfect fit reproduces the black contours exactly; the legend has to say
# that, or the three blues are unreadable.
# One legend entry per band (rather than one bundled "50/90/99%" label,
# which reads as if each colour were independently "above" its own level --
# they are nested: dark alone is the 50% core, and light is only the outer
# 90-99% ring, not the full 99% region).
fig.legend(
    [Patch(fc=BANDS[2], ec="none"), Patch(fc=BANDS[1], ec="none"),
     Patch(fc=BANDS[0], ec="none"), Line2D([0], [0], color="k", lw=0.6)],
    ["50% HPD (core)", "50-90% HPD", "90-99% HPD", "true HPD contours"],
    loc="upper center", bbox_to_anchor=(0.5, 0.078), ncol=4, frameon=False,
    handlelength=1.5, handletextpad=0.6, columnspacing=1.6, fontsize=7,
)
fig.subplots_adjust(wspace=0.14, hspace=0.10)
save(fig, "expressivity_grid")

# ----------------------------------------------------------------------------
# Figure 2: KL vs x_o, and KL at the hardest x_o vs capacity
# ----------------------------------------------------------------------------

all_labels = [lab for lab, *_ in CONFIGS]
order = [lab for lab in all_labels if lab not in HIDDEN]        # figures
affine_shown = [lab for lab in order if lab.startswith("Affine")]
shades = ["#a8c0e0", "#3d6cb8", "#12305e"][-len(affine_shown):] \
    if len(affine_shown) <= 3 else ["#a8c0e0", "#6d94cc", "#2f5ea8", "#12305e"]
colours = {lab: shades[i] for i, lab in enumerate(affine_shown)}
colours[order[-1]] = RED

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 3.0))

for lab in order:
    k = kls[lab]
    ls = DOTS if lab.endswith("$L=2$") and lab.startswith("Affine") else "-"
    ax1.plot(x_all, k.mean(0), color=colours[lab], lw=1.5, ls=ls, label=lab,
             marker="o", ms=2.6, markevery=(order.index(lab), 5))
    ax1.fill_between(x_all, k.min(0), k.max(0), color=colours[lab], alpha=0.13, lw=0)
ax1.set_yscale("log")
ax1.set_xlabel(r"$x_o$")
ax1.set_ylabel(r"$\mathrm{KL}\!\left(p(\theta\mid x_o)\,\|\,q_\phi(\theta\mid x_o)\right)$"
               " [nats]")
ax1.axvline(BIFURCATION, color=GREY, ls=DOTS, lw=0.9)
ax1.text(BIFURCATION - 0.14, 0.03, "bifurcation", transform=ax1.get_xaxis_transform(),
         rotation=90, va="bottom", ha="right", fontsize=6.2, color=GREY)
for xo in X_PANELS:                       # the four columns of figure 1
    ax1.plot([xo], [0], marker="^", ms=3.4, color="0.25",
             transform=ax1.get_xaxis_transform(), clip_on=False, zorder=5)
ax1.legend(loc="lower right", borderpad=0.4, handlelength=1.9, labelspacing=0.28)
finish(ax1)

aff = sorted((params[l], kl_at(l, X_HARD).mean()) for l in order if l.startswith("Affine"))
ax2.plot(*zip(*aff), color=GREY, lw=0.9, ls=DOTS, zorder=1)
for lab in order:
    k = kl_at(lab, X_HARD)
    spline = lab.startswith("RQS")
    ax2.errorbar(params[lab], k.mean(), yerr=[[k.mean() - k.min()], [k.max() - k.mean()]],
                 fmt="s" if spline else "o", color=colours[lab], ms=5.5, capsize=2,
                 lw=0.9, zorder=3)
    # anchor to the whisker end, so the label clears the error bar either way
    ax2.annotate(lab if spline else lab.split(", ")[1],
                 (params[lab], k.min() if spline else k.max()),
                 textcoords="offset points", xytext=(0, -9 if spline else 7),
                 ha="center", va="top" if spline else "bottom",
                 fontsize=6.4, color=colours[lab])
ax2.set_yscale("log")
ax2.set_xlabel("number of flow parameters")
ax2.set_ylabel(fr"$\mathrm{{KL}}$ at $x_o={X_HARD:g}$ [nats]")
ax2.set_xlim(0, 8.8e4)
ax2.set_ylim(1.5e-2, 1.1)
ax2.yaxis.set_minor_formatter(mpl.ticker.LogFormatterSciNotation(labelOnlyBase=False,
                                                                minor_thresholds=(2, 0.4)))
ax2.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))
finish(ax2)

fig.tight_layout()
save(fig, "expressivity_kl")

# ----------------------------------------------------------------------------
# LaTeX table
# ----------------------------------------------------------------------------

lines = [
    r"\begin{tabular}{lrr" + "r" * len(X_PANELS) + "}",
    r"\toprule",
    r" & & & \multicolumn{" + str(len(X_PANELS))
    + r"}{c}{$\mathrm{KL}(p \,\|\, q_\phi)$ [nats]} \\",
    r"\cmidrule(lr){4-" + str(3 + len(X_PANELS)) + "}",
    r"Flow & Params & Held-out NLL & "
    + " & ".join(fr"$x_o={v:g}$" for v in X_PANELS) + r" \\",
    r"\midrule",
]
for lab in all_labels:
    lines.append(
        f"{lab} & {params[lab]:,} & {nll[lab]:.4f} & "
        + " & ".join(f"{kl_at(lab, v).mean():.4f}" for v in X_PANELS) + r" \\"
    )
lines += [
    r"\midrule",
    fr"Entropy floor $\mathbb{{E}}_x H(\theta\mid x)$ & --- & {rs.FLOOR:.4f} & "
    + " & ".join("---" for _ in X_PANELS) + r" \\",
    r"\bottomrule", r"\end{tabular}",
]
(args.table_dir / "table_2_1_rosenbrock.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------
# Console summary
# ----------------------------------------------------------------------------

print(f"\n{'flow':16s} {'params':>7s} {'NLL':>8s} {'excess':>8s}  " +
      "  ".join(f"KL@{v:+.1f}" for v in X_PANELS))
print(f"{'entropy floor':16s} {'':>7s} {rs.FLOOR:8.4f}")
for lab in all_labels:
    print(f"{lab:16s} {params[lab]:7d} {nll[lab]:8.4f} {nll[lab]-rs.FLOOR:8.4f}  " +
          "  ".join(f"{kl_at(lab, v).mean():7.4f}" for v in X_PANELS))

with (args.table_dir / "table_2_1_rosenbrock.csv").open('w', newline='') as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(['Flow', 'Parameters', 'Held-out NLL', *[f'KL at x={v:g}' for v in X_PANELS]])
    for label in all_labels:
        writer.writerow([label, params[label], nll[label], *[kl_at(label,v).mean() for v in X_PANELS]])
