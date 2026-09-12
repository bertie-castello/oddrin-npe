from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES, portable_path

from pathlib import Path
import hashlib
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from oddrin_npe.core.plotting import PUBLICATION_RCPARAMS
from oddrin_npe.core.config import MULTI_T_PARAM_NAMES, MULTI_PARAM_NAMES, PARAM_NAMES


OUT = FIGURES

AUDIT = TABLES / "tail_parameters"

STEM = "posterior_marginals_gaussian_student_t_tau_nu"

SPECS = (
    ("Multivariate Student-t NPE", "multivariate_student_t", "pooled_across_impacts", 524288,
     MULTI_T_PARAM_NAMES, "#0072B2"),
    ("Mortality-only Student-t NPE", "univariate_student_t", "hierarchical_mortality", 61440,
     list(PARAM_NAMES) + ["nu"], "#D55E00"),
    ("Multivariate Gaussian NPE", "multivariate_gaussian", "pooled_across_impacts", 245760,
     MULTI_PARAM_NAMES, "#0072B2"),
    ("Mortality-only Gaussian NPE", "univariate_gaussian", "hierarchical_mortality", 61440,
     PARAM_NAMES, "#D55E00"),
)

def main(output_dir=None):
    global OUT
    OUT = Path(output_dir or FIGURES)
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    draws, sources, summaries = {}, [], []
    for label, model, encoder, budget, names, colour in SPECS:
        blocks = []
        parameters = [name for name in ("tau", "nu") if name in names]
        for repetition in range(3):
            run = f"{model}__{encoder}__n{budget}__seed{repetition}"
            path = (RESULTS / "benchmarks"
                    / f"core_models_seed{repetition}" / "runs" / run / "posterior.pt")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            spec = payload["metadata"]["spec"]
            assert spec == {"model_id": model, "bank_size": budget, "encoder": encoder}
            theta = payload["theta"].numpy().astype(float)
            assert theta.ndim == 2 and theta.shape[1] == len(names)
            block = theta[:, [names.index(name) for name in parameters]]
            assert np.isfinite(block).all()
            assert ((block[:, 0] >= 0) & (block[:, 0] <= 2)).all()
            if "nu" in parameters:
                assert ((block[:, 1] >= 2) & (block[:, 1] <= 30)).all()
            blocks.append(block)
            sources.append({"model": label, "path": str(path.relative_to(ROOT)),
                            "draws": len(block),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        assert len({len(block) for block in blocks}) == 1
        draws[label] = np.concatenate(blocks)
        for column, parameter in enumerate(parameters):
            x = draws[label][:, column]
            q05, median, q95 = np.quantile(x, [.05, .5, .95])
            summaries.append(dict(model=label, parameter=parameter, draws=len(x),
                                  simulations_per_fit=budget, mean=x.mean(),
                                  sd=x.std(ddof=1), q05=q05, median=median, q95=q95))

    # Fixed shared bins preserve the hard prior bounds and match the reference
    # histogram figure without imposing a KDE near the tau boundary.
    with plt.rc_context(PUBLICATION_RCPARAMS | {
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 11,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.55))
        for col, (parameter, bounds, title) in enumerate((
            ("tau", (0, 2), r"(a) $\tau$"),
            ("nu", (2, 30), r"(b) $\nu$ (Student-$t$)"),
        )):
            ax = axes[col]
            edges = np.linspace(*bounds, 29)
            prior = 1 / (bounds[1] - bounds[0])
            ax.stairs(np.full(28, prior), edges, fill=True, color="#B8B8B8",
                      alpha=.38, linewidth=0, zorder=1)
            for label, _, _, _, names, colour in SPECS:
                if parameter not in names:
                    continue
                density, _ = np.histogram(draws[label][:, col], bins=edges, density=True)
                assert np.isclose(np.sum(density * np.diff(edges)), 1)
                if label == "Multivariate Student-t NPE":
                    ax.stairs(density, edges, fill=True, color=colour, alpha=.25,
                              linewidth=0, zorder=2)
                ax.stairs(density, edges, color=colour, linewidth=1.3,
                          linestyle="--" if "Gaussian" in label else "-",
                          zorder=3)
            ax.set(xlim=bounds, ylim=(0, None), ylabel="Density")
            ax.set_title(title, pad=8)
            ax.set_xticks([0, .5, 1, 1.5, 2] if parameter == "tau" else [2, 10, 20, 30])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(pad=3)
            ax.margins(y=.08)

        scope_handles = [
            Patch(facecolor="#B8B8B8", alpha=.38, label="Prior"),
            Line2D([0], [0], color="#0072B2", lw=1.6, label="Multivariate NPE"),
            Line2D([0], [0], color="#D55E00", lw=1.6, label="Mortality-only NPE"),
        ]
        family_handles = [
            Line2D([0], [0], color="0.25", lw=1.3, linestyle="-", label="Student-$t$ errors"),
            Line2D([0], [0], color="0.25", lw=1.3, linestyle="--", label="Gaussian errors"),
        ]
        fig.legend(handles=scope_handles, loc="upper center", bbox_to_anchor=(.5, 1),
                   ncol=3, frameon=False, columnspacing=2, handlelength=2.2)
        fig.legend(handles=family_handles, loc="upper center", bbox_to_anchor=(.5, .91),
                   ncol=2, frameon=False, columnspacing=2, handlelength=2.2)
        fig.subplots_adjust(left=.09, right=.985, bottom=.13, top=.71, wspace=.29)
        fig.savefig(OUT / f"{STEM}.pdf", metadata={
            "Title": "Gaussian and Student-t posterior marginals for tau and nu",
            "Subject": "Multivariate and mortality-only NPE posterior ensembles",
        })
        fig.savefig(OUT / f"{STEM}.png", dpi=400)
        plt.close(fig)

    summary = pd.DataFrame(summaries)
    summary.to_csv(AUDIT / "posterior_summary.csv", index=False)
    (AUDIT / "manifest.json").write_text(json.dumps({
        "sources": sources, "parameters": ["tau", "nu"],
        "aggregation": "Equal-weight mixture of the archived posterior fits",
        "histogram_bins": 28, "prior": {"tau": [0, 2], "nu": [2, 30]},
        "outputs": [portable_path(OUT / f"{STEM}.{ext}") for ext in ("pdf", "png")],
    }, indent=2) + "\n")
    return [OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"]
