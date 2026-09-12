"""Shared styling and export helper for the report figures."""
from __future__ import annotations
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

PUBLICATION_RCPARAMS = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.labelsize": 6.25,
    "ytick.labelsize": 6.25,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "0.75",
    "legend.fancybox": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

def save_publication_figure(
    figure: mpl.figure.Figure,
    directory: str | Path,
    stem: str,
    *,
    dpi: int = 400,
    close: bool = True,
) -> tuple[Path, Path]:
    """Save a figure as vector PDF and high-resolution PNG.

    Returns ``(pdf_path, png_path)``.  The figure is closed by default to make
    batch rendering safe; pass ``close=False`` when further edits are needed.
    """

    if not stem or Path(stem).name != stem or Path(stem).suffix:
        raise ValueError("stem must be a non-empty filename stem without a suffix")
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / f"{stem}.pdf"
    png = output / f"{stem}.png"
    with mpl.rc_context(PUBLICATION_RCPARAMS):
        figure.savefig(pdf, bbox_inches="tight")
        figure.savefig(png, dpi=int(dpi), bbox_inches="tight")
    if close:
        plt.close(figure)
    return pdf, png
