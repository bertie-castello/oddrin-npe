# Data and report evidence

The `shareable` project contains the input data, trained checkpoints and
compact numerical evidence used by Draft 9 of the MSc thesis. Its scripts
read this tree directly. They do not need the private legacy workspace or the
older `artifacts-v0.2.0` GitHub release.

## Inputs

`data/oddrin/` contains the 170 earthquake event exports: 113 training events
and 57 held-out events. `Train/`, `Test/` and `hazinfo/` hold cell covariates,
exposure and hazard information. The seven remaining files provide mortality
polygons, cell-grid indices, multivariate impacts, building exposure and
observed event totals. These are the complete processed inputs used by the
Python data loaders. Original R event-object exports and superseded processed
files are retained in the private legacy archive.

Event filenames preserve the original event identifiers. Event 126 is an
empty placeholder in the JSON indexing convention, not an additional event.
The loaders sort training and test filenames separately and validate their
alignment. Simulation caches are regenerated under `.cache/`.

`data/reference/abc_smc_reference.rds` contains the ABC-SMC reference posterior
archive. The Python reference loader selects the final completed population,
uses its importance weights and maps its parameter order to the Python
simulator. The reported comparisons use regenerated ABC predictive samples
under this simulator. Re-running the original ABC-SMC fitting procedure is
outside the scope of this NPE companion package.

`data/event_anatomy/` contains the four small exports required to draw the
three introductory maps. Their plotting code is in `plots/introduction/`.

The scientific data came from the existing ODDRIN exports supplied with this
research project. Their inclusion does not create a new license for the
underlying source datasets. Consult the thesis references and the original
data providers for their terms and attribution.

## Checkpoints and results

`checkpoints/` separates fitted model weights from figure data. `core_models/`
contains the Gaussian, Student-t and local Student-t fits and the reported
pooling/budget ablations. `embedding_width/` contains the four final context
widths. `sbc/` contains the three fits used in the simulation-based calibration
figures. `rosenbrock/` contains the illustrative flow fits; `gbi/` contains the
reported fitted cost network.

`results/benchmarks/` contains selected predictive and posterior samples.
The directory names state the model, encoding, simulation count and fit seed.
`results/comparison/` contains the compact SBC evidence and inputs for the
simulation-recovery and CRPS forest plots. `results/embedding_width/` contains
the predictive samples for the four context-width comparisons.
`results/model_alterations/` contains only the spatial-kernel, nonlinear-MMI
and zero-deflation evidence used in the report. Its
`nonlinear_repeated_splits/` subdirectory holds the original two assignments
and all 18 individual fold/seed score reports, which reproduce the nonlinear
aggregate and its confidence interval without relying on a stored aggregate. `results/robustness/` contains
RNPE mixing diagnostics and GBI posterior predictive samples.

The report combines several distinct comparisons:

| Report material | Fitted evidence |
|---|---|
| Tables 4.1, 4.3, 5.2, 6.1 and A.1 | Individual fits; core-model comparisons use seed 0 |
| Figures 4.3–4.5 | Equal-weight three-fit Gaussian evidence, seeds 0–2 |
| Figure 6.1 | Equal-weight posterior samples from the four core models, seeds 0–2 |
| Figure 6.2 | Individual local Student-t and comparison fits |
| Table 6.2 | Arithmetic means of separately evaluated spatial fits, seeds 31–33 |
| Appendix A.2 | Seed-matched spatial comparison on 57 events; nonlinear MMI uses a repeated-split 170-event aggregate |

RNPE traces intentionally show inadequate mixing; they are not presented as
samples from a converged posterior. RNPE retained dimensions are recorded
historical fit metadata, while nominal dimensions are recalculated from the
public observation layout. The three-channel retained dimension (205) is
recorded in the report; its original fit checkpoint was not identified.

## Reproducing tables

From the project root, run:

```bash
python -m evaluation.report_tables
```

This generates nine numerical result tables as CSV and LaTeX fragments in
`tables/`. It recomputes CRPS, threshold-weighted CRPS and paired bootstrap
intervals from predictive samples for Tables 4.1, 4.3, 5.2, 6.1 and A.1.
Table 6.2 is recalculated from the retained individual-fit scores; Appendix
A.2 combines retained paired spatial summaries with nonlinear-MMI results
reaggregated from all 18 original per-cell event-score reports and the two
original split assignments. Nonlinear confidence intervals are recomputed
after averaging seeds and repeats for each event. The
Rosenbrock table is produced with the introductory flow figures.

The all-impact bootstrap uses the observed event cohort for each estimand;
building event totals and polygons cover different event sets. Bootstrap
intervals can therefore differ slightly from the report while the archived
predictive samples and point scores agree. `--seed` and `--resamples` control
the regenerated predictive-comparison intervals. The nonlinear archived
aggregate follows its original 20,000-resample protocol and seed 26214101.

One report rounding discrepancy is retained transparently: the local Student-t
polygon-equal tail score is 0.017864626985762425 in both the archived score
file and the recomputed predictions. It rounds to 0.01786; Draft 9 prints
0.01787. Generated tables use the computed value.

The GBI checkpoint uses inverse temperature 0.0316 for the **sum** of 113
event costs. This equals 3.5708 for the **mean** event cost, shown as 3.57 in
the report. These are the same target distribution.

The computational-cost table distinguishes recorded training time, a bank
build estimate scaled from a later run, and a published ABC-SMC runtime.
It is not a common-hardware timing experiment. The report's runtime-based
ABC simulation estimate is 18,750,000; the older archive labels the budget
as 2,500,000. Generated report tables use the runtime-based figure and do not
reinterpret the archived particles.

## Integrity and scope

`data/asset_manifest.json` records each retained asset's public path, size
and SHA-256 hash, together with its original relative path and source hash.
Where a broad historical audit was reduced to report-only records, both
hashes and the transformation are recorded. A source path is provenance,
not a runtime dependency. Report-only metadata has an explicit evidence
field rather than a fabricated source-file hash.

No retained data or checkpoint file exceeds GitHub's 100 MB individual-file
limit. The public project does not contain the old simulation banks. The
model scripts regenerate simulation banks from the bundled inputs; retaining
trained weights and compact forecast samples lets recipients reproduce the
report figures and scores without first repeating the expensive training.
