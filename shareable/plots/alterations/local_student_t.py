from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from oddrin_npe.core.plotting import PUBLICATION_RCPARAMS
from plots._paths import ROOT, RESULTS, FIGURES, TABLES

SPECS = [
    ("ABC--SMC", "abc_smc__joint_reference", 2500000, "reference"),
    ("Joint Gaussian", "multivariate_gaussian__pooled_across_impacts__n245760__seed0", 245760, "gaussian"),
    ("Joint Student-t", "multivariate_student_t__pooled_across_impacts__n524288__seed0", 524288, "student_t"),
    ("Mortality Gaussian", "univariate_gaussian__hierarchical_mortality__n61440__seed0", 61440, "gaussian"),
    ("Mortality Student-t", "univariate_student_t__hierarchical_mortality__n61440__seed0", 61440, "student_t"),
    ("Gaussian event / local Student-t", "univariate_local_student_t__hierarchical_mortality__n61440__seed0", 61440, "local_t"),
]

def main(output_dir=None):
    """Render Figure 6.2 from four single seed-0 posterior fits."""
    figdir = Path(output_dir or FIGURES)
    figdir.mkdir(parents=True, exist_ok=True)
    posteriors = {}
    for label, run, budget, family in SPECS:
        if family == "reference":
            continue
        group = "local_student_t_seed0" if family == "local_t" else "core_models_seed0"
        payload = torch.load(RESULTS / "benchmarks" / group / "runs" / run / "posterior.pt", map_location="cpu", weights_only=False)
        theta = payload["theta"].numpy().astype(float)
        arrays = {"tau": theta[:, 1]}
        if family in ("student_t", "local_t"):
            arrays["nu_local" if family == "local_t" else "nu"] = theta[:, -1]
        posteriors[label] = arrays
    # Each line is a single seed-0 fit, never a mixture of archived seeds.
    plot_specs=[("Joint Gaussian","#0072B2","--"),
                ("Joint Student-t","#0072B2","-"),
                ("Mortality Student-t","#D55E00","-"),
                (SPECS[-1][0],"#009E73","-")]
    with plt.rc_context(PUBLICATION_RCPARAMS|{"font.size":9,"axes.labelsize":9,
        "axes.titlesize":11,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8}):
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.65))
        for j,(name,bounds,title) in enumerate([
            ("tau",(0,2),r"(a) $\tau$"),("nu",(2,30),r"(b) $\nu$ / $\nu_{\mathrm{L}}$")]):
            ax=axes[j]
            edges=np.linspace(*bounds,29)
            ax.stairs(np.full(28,1/(bounds[1]-bounds[0])),edges,fill=True,
                      color="#B8B8B8",alpha=.38,lw=0,zorder=1)
            for label,color,ls in plot_specs:
                key="nu_local" if name=="nu" and label==SPECS[-1][0] else name
                if key not in posteriors[label]: continue
                density,_=np.histogram(posteriors[label][key],bins=edges,density=True)
                if label==SPECS[-1][0]:
                    ax.stairs(density,edges,fill=True,color=color,alpha=.17,lw=0,zorder=2)
                ax.stairs(density,edges,color=color,ls=ls,lw=1.35,zorder=3)
            ax.set(xlim=bounds,ylim=(0,None),ylabel="Density")
            ax.set_title(title,pad=8)
            ax.set_xticks([0,.5,1,1.5,2] if j==0 else [2,10,20,30])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.spines[["top","right"]].set_visible(False)
        handles=[Line2D([0],[0],color=c,ls=ls,lw=1.4,label=label.replace("Student-t","Student-$t$"))
                 for label,c,ls in plot_specs]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,1.005),
                   ncol=2,frameon=False,columnspacing=1.8,handlelength=2.4)
        fig.legend(handles=[Patch(facecolor="#B8B8B8",alpha=.38,label="Prior")],
                   loc="upper center",bbox_to_anchor=(.5,.86),frameon=False)
        fig.subplots_adjust(left=.09,right=.985,bottom=.13,top=.70,wspace=.29)
        stem="posterior_marginals_local_student_t_tau_nu_seed0"
        fig.savefig(figdir/f"{stem}.pdf",metadata={"Title":"Local Student-t error experiment: seed-0 posterior comparison"})
        fig.savefig(figdir/f"{stem}.png",dpi=400)
        plt.close(fig)
    return [figdir / f"{stem}.pdf", figdir / f"{stem}.png"]
