"""Figures: the anatomy of one ODDRIN event.

Three stages, one real event (EQ20191029PHL_125, Cotabato, Mindanao, 29 Oct
2019), all drawn on that event's own 2.5' x 2.5' grid:

  1  HAZARD      H ShakeMaps, one per shock, sharing the grid.
  2  COVARIATES  exposure and vulnerability layers, resampled onto the same
                 grid from sources with different native supports -- some
                 continuous rasters, some piecewise constant over the
                 reporting regions of a subnational database.
  3  IMPACT      observation polygons, whose geometry depends on the impact
                 type; deaths are drawn per cell and summed over them.

Each stage is written as its own figure, plus a combined stack of all three.
The figures carry no titles or captions -- panels are lettered (a), (b), ...
so a LaTeX caption can do the explaining -- and are typeset in Computer
Modern to match the surrounding document.

Polygon boundaries: the source polygons OVERLAP on shared border cells (for
this event, 827 of the 2,247 building-damage cells belong to two polygons and
294 to three), because each admin polygon is rasterised independently and any
cell it touches is claimed. Outlining each polygon separately therefore draws
two parallel lines one cell apart along every shared border. Instead each cell
is assigned to exactly one polygon -- smaller polygons win, so they keep their
border cells -- and the edges drawn are those between differently-labelled
cells, which gives one line per boundary.

Input: cache/fig_event/, written by scripts/fig_event_anatomy_export.R.

Run:  .venv/bin/python -W ignore scripts/fig_event_anatomy.py
"""
import json
import os
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, LogNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR

FIG_DIR = CACHE_DIR / "fig_event"
OUT_DIR = OUTPUT_DIR / "anatomy_of_the_data"

# --- palette -----------------------------------------------------------------
# One hue per role. Checked for CVD separation before use: worst normal-vision
# OKLab dE 16.3, worst deuteranope 9.9, worst protanope 13.4 over all pairs.
# Aqua sits below 3:1 on white, so every hue also carries a direct label.
INK, MUTED, HAIR = "#0b0b0b", "#4a4a47", "#d5d4cd"
GRIDLINE = "#c9c8c1"          # the 2.5' cell grid
C_IN = "#2a78d6"              # blue    - model inputs (hazard, covariates)
C_MORT = "#eb6834"            # orange  - mortality
C_BD = "#1baf7a"              # aqua    - building damage
C_DISP = "#4a3aa7"            # violet  - displacement
TINT = {C_MORT: "#fdece4", C_BD: "#e6f5ef", C_DISP: "#eceaf5"}


def ramp(name, lo=0.10, hi=0.98, n=256):
    """Single-hue sequential ramp, trimmed so the light end stays visible."""
    cm = ListedColormap(plt.get_cmap(name)(np.linspace(lo, hi, n)))
    cm.set_bad("white")
    return cm


CM_IN, CM_MORT = ramp("Blues"), ramp("Oranges")
CM_BD, CM_DISP = ramp("BuGn"), ramp("Purples")


def use_computer_modern():
    """Typeset through LaTeX so the figures match the document's default font;
    fall back to matplotlib's bundled Computer Modern if no TeX is reachable.
    Either way the strings below are written LaTeX-safe, so both paths agree."""
    for d in ("/Library/TeX/texbin", "/usr/local/texlive/bin"):
        if os.path.isdir(d) and d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + d
    mpl.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "font.serif": ["Computer Modern Roman"]})
    try:
        f = plt.figure(); f.text(0.5, 0.5, r"test $10^{2}$"); f.canvas.draw()
        plt.close(f)
        return True
    except Exception as exc:
        plt.close("all")
        mpl.rcParams.update({"text.usetex": False, "font.family": "serif",
                             "font.serif": ["cmr10", "DejaVu Serif"],
                             "mathtext.fontset": "cm",
                             "axes.unicode_minus": False})
        print(f"  (no working LaTeX: {type(exc).__name__}; using bundled cmr10)")
        return False


mpl.rcParams.update({"font.size": 7.0, "axes.linewidth": 0.4,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 400})

# --- page geometry (inches; y is measured downwards from the top) ------------
FW, GAP, NCOL = 6.3, 0.09, 4
MARGIN_L, MARGIN_R = 0.10, 0.10
H_PTITLE, GAP_TITLE = 0.17, 0.035
H_CB, H_CBTICK, H_CBLAB = 0.042, 0.115, 0.135
PAD_TOP, PAD_BOT, PAD_STAGE = 0.10, 0.13, 0.24

FS_TITLE, FS_CBLAB, FS_TICK, FS_KEY = 7.6, 6.2, 5.6, 6.2


class Page:
    """Turns inch coordinates (y from the top) into figure fractions."""

    def __init__(self, pw, height, aspect):
        self.pw, self.ph = pw, pw * aspect
        self.fw, self.fh = FW, height
        self.x0 = (FW - (NCOL * pw + (NCOL - 1) * GAP)) / 2

    def col(self, k):
        return self.x0 + k * (self.pw + GAP)

    def rect(self, x, ytop, w, h):
        return [x / self.fw, (self.fh - ytop - h) / self.fh,
                w / self.fw, h / self.fh]

    def fxy(self, x, ytop):
        return x / self.fw, (self.fh - ytop) / self.fh


def stage_block_height(ph):
    return H_PTITLE + GAP_TITLE + ph + 0.05 + H_CB + H_CBTICK + H_CBLAB


# --- data --------------------------------------------------------------------
def load():
    meta = json.load(open(FIG_DIR / "meta.json"))
    cells = pd.read_csv(FIG_DIR / "cells.csv")
    polys = json.load(open(FIG_DIR / "polygons.json"))
    impact = pd.DataFrame(json.load(open(FIG_DIR / "impact.json")))
    for p in polys:                       # jsonlite unboxes length-1 vectors
        idx = p["indexes"]
        p["indexes"] = np.asarray([] if idx is None else
                                  [idx] if isinstance(idx, int) else idx, dtype=int)
    return meta, cells, {p["i"]: p for p in polys}, impact


def grid(cells, col, nrow, ncol):
    out = np.full(nrow * ncol, np.nan)
    out[cells["cell"].to_numpy() - 1] = cells[col].to_numpy(dtype=float)
    return out.reshape(nrow, ncol)


def mask_from(indexes, nrow, ncol):
    m = np.zeros(nrow * ncol, dtype=bool)
    m[np.asarray(indexes, dtype=int) - 1] = True
    return m.reshape(nrow, ncol)


def label_field(kind, impact, polys, nrow, ncol):
    """One polygon per cell, plus that polygon's observed value.

    The source polygons overlap on shared border cells; painting the largest
    first lets the smaller ones keep theirs, so every polygon survives and no
    boundary is drawn twice."""
    rows = impact[impact["impact"] == kind]
    items = [(int(pid), float(o), mask_from(polys[pid]["indexes"], nrow, ncol))
             for pid, o in zip(rows["polygon"], rows["observed"])]
    items.sort(key=lambda t: -t[2].sum())
    lab = np.full((nrow, ncol), -1, dtype=int)
    val = np.full((nrow, ncol), np.nan)
    for pid, obs, m in items:
        lab[m], val[m] = pid, obs
    return lab, val


def region_edges(label, ext):
    """Segments between differently-labelled cells: one line per boundary."""
    nrow, ncol = label.shape
    x0, x1, y0, y1 = ext
    rx, ry = (x1 - x0) / ncol, (y1 - y0) / nrow
    segs = []
    pad = np.full((nrow, ncol + 2), -1, dtype=int); pad[:, 1:-1] = label
    for r, c in zip(*np.nonzero(pad[:, 1:] != pad[:, :-1])):
        x = x0 + c * rx
        segs.append(((x, y1 - (r + 1) * ry), (x, y1 - r * ry)))
    pad = np.full((nrow + 2, ncol), -1, dtype=int); pad[1:-1, :] = label
    for r, c in zip(*np.nonzero(pad[1:, :] != pad[:-1, :])):
        y = y1 - r * ry
        segs.append(((x0 + c * rx, y), (x0 + (c + 1) * rx, y)))
    return segs


# --- drawing helpers ---------------------------------------------------------
def basemap(ax, ext, nrow, ncol):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("white")
    for s in ax.spines.values():
        s.set(color=HAIR, linewidth=0.5)
    x0, x1, y0, y1 = ext
    segs = [((x0 + c * (x1 - x0) / ncol, y0), (x0 + c * (x1 - x0) / ncol, y1))
            for c in range(ncol + 1)]
    segs += [((x0, y1 - r * (y1 - y0) / nrow), (x1, y1 - r * (y1 - y0) / nrow))
             for r in range(nrow + 1)]
    ax.add_collection(LineCollection(segs, colors=GRIDLINE, linewidths=0.09,
                                     zorder=4, alpha=0.55))


def show(ax, arr, ext, cmap, z=2, **kw):
    im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap,
                   interpolation="nearest", **kw)
    im.set_zorder(z)
    return im


def flat(ax, mask, ext, color, z=1):
    show(ax, np.where(mask, 0.0, np.nan), ext, ListedColormap([color]),
         z=z, vmin=0, vmax=1)


def head(ax, letter, title):
    """Panel label, offset in points so it never depends on the axes' size."""
    ax.annotate(f"({letter}) {title}", xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 4.5), textcoords="offset points", fontsize=FS_TITLE,
                color=INK, ha="left", va="baseline", annotation_clip=False)


def cbar(fig, pg, im, x, ytop, w, label, ticks=None, labels=None):
    cax = fig.add_axes(pg.rect(x, ytop, w, H_CB))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.ax.set_xticklabels(labels if labels is not None
                              else [f"{t:g}" for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=FS_TICK, length=1.5, width=0.35, pad=1.2,
                      colors=MUTED)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=FS_CBLAB, color=MUTED, labelpad=2.0)
    return cb


def key(fig, pg, x, ytop, entries, dy=0.125):
    for i, (lab, color) in enumerate(entries):
        fx, fy = pg.fxy(x, ytop + i * dy)
        fig.add_artist(mpl.lines.Line2D([fx, fx + 0.10 / pg.fw], [fy] * 2,
                                        color=color, lw=1.3,
                                        transform=fig.transFigure))
        fig.text(fx + 0.13 / pg.fw, fy - 0.0024, lab, fontsize=FS_KEY,
                 color=INK, va="baseline", ha="left")


def logticks(vmax):
    t = [10 ** k for k in range(0, int(np.floor(np.log10(vmax))) + 1)]
    return t, [f"$10^{{{int(np.log10(v))}}}$" if v >= 100 else f"{v:g}"
               for v in t]


# --- the three stages --------------------------------------------------------
def draw_stage1(fig, pg, y, D, lets):
    ext, nrow, ncol = D["ext"], D["nrow"], D["ncol"]
    y_map = y + H_PTITLE + GAP_TITLE
    vmin, vmax = 4.3, float(np.nanmax(np.stack(D["hz"])))
    for k in range(D["H"]):
        ax = fig.add_axes(pg.rect(pg.col(k), y_map, pg.pw, pg.ph))
        basemap(ax, ext, nrow, ncol)
        m = np.where(D["hz"][k] >= vmin, D["hz"][k], np.nan)
        im = show(ax, m, ext, CM_IN, vmin=vmin, vmax=vmax)
        head(ax, next(lets), f"Shock {k + 1}")
    cbar(fig, pg, im, pg.col(0), y_map + pg.ph + 0.05,
         NCOL * pg.pw + (NCOL - 1) * GAP,
         "ShakeMap intensity (MMI), one shared scale",
         ticks=[4.3, 5, 6, 7, np.floor(vmax * 10) / 10])
    return y_map + pg.ph + 0.05 + H_CB + H_CBTICK + H_CBLAB


def draw_stage2(fig, pg, y, D, lets):
    ext, nrow, ncol = D["ext"], D["nrow"], D["ncol"]
    y_map = y + H_PTITLE + GAP_TITLE
    y_cb = y_map + pg.ph + 0.05

    def cov(k, arr, title, label, log=False, ticks=None, labels=None):
        ax = fig.add_axes(pg.rect(pg.col(k), y_map, pg.pw, pg.ph))
        basemap(ax, ext, nrow, ncol)
        a = np.where(arr > 0, arr, np.nan) if log else arr
        kw = dict(norm=LogNorm(vmin=max(np.nanmin(a), 1e-3), vmax=np.nanmax(a))) \
            if log else {}
        im = show(ax, a, ext, CM_IN, **kw)
        head(ax, next(lets), title)
        cbar(fig, pg, im, pg.col(k), y_cb, pg.pw, label, ticks=ticks,
             labels=labels)
        return ax

    t, tl = logticks(np.nanmax(D["pop"]))
    cov(0, D["pop"], "Population", "people per cell", log=True,
        ticks=t[1:], labels=tl[1:])
    ax = cov(1, D["shdi"], "SHDI", "subnational HDI", ticks=[0.61, 0.65, 0.69])
    levels = np.unique(D["shdi"][np.isfinite(D["shdi"])])
    lab = np.full((nrow, ncol), -1, dtype=int)
    for i, v in enumerate(levels):
        lab[np.isfinite(D["shdi"]) & (D["shdi"] == v)] = i
    ax.add_collection(LineCollection(region_edges(lab, ext), colors="white",
                                     linewidths=0.7, zorder=7))
    cov(2, D["eqf"], "EQFreq", "long-run PGA", ticks=[0.4, 0.6, 0.8])
    cov(3, D["vs30"], "Vs30", "shear-wave velocity (m s$^{-1}$)",
        ticks=[300, 500, 700])
    return y_map + pg.ph + 0.05 + H_CB + H_CBTICK + H_CBLAB


def draw_stage3(fig, pg, y, D, lets):
    ext, nrow, ncol = D["ext"], D["nrow"], D["ncol"]
    impact, polys = D["impact"], D["polys"]
    y_map = y + H_PTITLE + GAP_TITLE
    y_cb = y_map + pg.ph + 0.05

    def panel(k, kind, color, cmap, title, cblab, ticks=None, labels=None,
              lw=0.45, bar=True):
        lab, val = label_field(kind, impact, polys, nrow, ncol)
        ax = fig.add_axes(pg.rect(pg.col(k), y_map, pg.pw, pg.ph))
        basemap(ax, ext, nrow, ncol)
        flat(ax, (lab >= 0) & ~(val > 0), ext, TINT[color], z=2)
        im = show(ax, np.where(val > 0, val, np.nan), ext, cmap, z=3,
                  norm=LogNorm(vmin=1, vmax=max(np.nanmax(val), 1.0)))
        ax.add_collection(LineCollection(region_edges(lab, ext), colors=color,
                                         linewidths=lw, zorder=7))
        head(ax, next(lets), title)
        if bar:
            cbar(fig, pg, im, pg.col(k), y_cb, pg.pw, cblab, ticks=ticks,
                 labels=labels)
        else:
            # a single observed value has no range to ramp over, so the panel
            # gets the label without the bar
            fx, fy = pg.fxy(pg.col(k) + pg.pw / 2,
                            y_cb + H_CB + H_CBTICK + 0.055)
            fig.text(fx, fy, cblab, fontsize=FS_CBLAB, color=MUTED,
                     ha="center", va="baseline")

    panel(0, "mortality", C_MORT, CM_MORT, "Mortality", "observed deaths",
          ticks=[1, 2, 4, 8], labels=["1", "2", "4", "8"], lw=0.6)
    panel(1, "displacement", C_DISP, CM_DISP, "Displacement",
          "one polygon, 223,105 people", lw=1.1, bar=False)
    t, tl = logticks(float(impact[impact["impact"] == "buildDam"]["observed"].max()))
    panel(2, "buildDam", C_BD, CM_BD, "Building damage", "houses damaged",
          ticks=t[1:], labels=tl[1:])

    ax = fig.add_axes(pg.rect(pg.col(3), y_map, pg.pw, pg.ph))
    basemap(ax, ext, nrow, ncol)
    for kind, color, lw in (("buildDam", C_BD, 0.45), ("mortality", C_MORT, 0.8),
                            ("displacement", C_DISP, 1.3)):
        lab, _ = label_field(kind, impact, polys, nrow, ncol)
        ax.add_collection(LineCollection(region_edges(lab, ext), colors=color,
                                         linewidths=lw, zorder=7))
    head(ax, next(lets), "All three, overlaid")
    key(fig, pg, pg.col(3), y_cb + 0.045,
        [("displacement $\\cdot$ 1", C_DISP), ("mortality $\\cdot$ 12", C_MORT),
         ("building damage $\\cdot$ 164", C_BD)])
    return y_map + pg.ph + 0.05 + H_CB + H_CBTICK + H_CBLAB


DRAW = {1: draw_stage1, 2: draw_stage2, 3: draw_stage3}


# --- assembly ----------------------------------------------------------------
def render(D, stages, name):
    aspect = D["nrow"] / D["ncol"]
    pw = (FW - MARGIN_L - MARGIN_R - (NCOL - 1) * GAP) / NCOL
    height = (PAD_TOP + PAD_BOT + len(stages) * stage_block_height(pw * aspect)
              + PAD_STAGE * (len(stages) - 1))

    pg = Page(pw, height, aspect)
    fig = plt.figure(figsize=(pg.fw, pg.fh))
    fig.patch.set_facecolor("white")
    lets = iter("abcdefghijklmnopqrstuvwxyz")
    y = PAD_TOP
    for s in stages:
        y = DRAW[s](fig, pg, y, D, lets) + PAD_STAGE

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{e}", facecolor="white")
    plt.close(fig)
    print(f"  {name:22} {pg.fw:.2f} x {pg.fh:.2f} in   "
          f"(panel {pg.pw:.2f} x {pg.ph:.2f})")


def main():
    tex = use_computer_modern()
    meta, cells, polys, impact = load()
    nrow, ncol = meta["nrow"], meta["ncol"]
    haz_cols = [c for c in cells.columns if c.startswith("hazMean")]
    D = {"ext": tuple(meta["ext"]), "nrow": nrow, "ncol": ncol,
         "H": len(haz_cols), "impact": impact, "polys": polys,
         "hz": [grid(cells, c, nrow, ncol) for c in haz_cols],
         "pop": grid(cells, "Population", nrow, ncol),
         "shdi": grid(cells, "SHDI", nrow, ncol),
         "eqf": grid(cells, "EQFreq", nrow, ncol),
         "vs30": grid(cells, "Vs30", nrow, ncol)}

    print(f"writing to {OUT_DIR}  (LaTeX typesetting: {tex})")
    for s, nm in ((1, "hazard"), (2, "covariates"), (3, "impact")):
        render(D, [s], f"anatomy_{s}_{nm}")
    render(D, [1, 2, 3], "anatomy_combined")


if __name__ == "__main__":
    main()
