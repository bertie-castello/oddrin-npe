# Neural posterior estimation for earthquake impacts

Reproducible code, data and results for Umberto Castello’s Oxford MSc thesis,
*Neural Posterior Estimation for Earthquake Impact Prediction: Extensions to the
ODDRIN Model* (2026, Draft 9).

This directory is a standalone project. It contains the analyses used in the
report, including its introductory examples, calibration experiments, robust
inference attempts and selected simulator alterations. All inputs required to
rebuild the report figures and numerical tables are included. No access to the
original research workspace or private release downloads is required.

## Get started

Clone the public thesis companion:

```bash
git clone https://github.com/bertie-castello/oddrin-npe-thesis.git
cd oddrin-npe-thesis
```

If you already have this standalone directory, run the commands below from it
(`cd shareable` inside the private research repository).
Python 3.11–3.13 is recommended. `requirements-tested.txt` records the fresh
Python 3.13/macOS environment used for verification; the package requirements
allow compatible versions on other platforms.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m tools.verify_assets
python -m pytest -q
```

Recompute the numerical tables and redraw the report figures from the supplied
predictive samples, posterior samples and diagnostic artifacts:

```bash
python -m evaluation.report_tables
python -m plots.reproduce
```

The two architecture diagrams need `pdflatex`, TikZ and the `standalone` package.
On Ubuntu, install the diagram and Matplotlib typesetting dependencies:

```bash
sudo apt-get install texlive-latex-extra texlive-pictures \
  texlive-fonts-recommended lmodern cm-super dvipng
```

MacTeX also supplies the TeX packages. To redraw the statistical figures without
TeX, use `python -m plots.reproduce --skip-diagrams`.

## Find your way around

| Directory | Contents |
| --- | --- |
| `data/` | Earthquake inputs, ABC–SMC reference posterior, event illustration data and asset checksums |
| `src/oddrin_npe/` | Simulators, priors, embeddings, flows, inference and scoring implementations |
| `models/` | Commands for fitting models, calibration and robust inference |
| `examples/` | The conditional Rosenbrock flow used in Chapter 2 |
| `checkpoints/` | Selected fitted networks used in the report |
| `results/` | The retained predictive, posterior and diagnostic inputs underlying the report |
| `evaluation/` | Numerical table and score reconstruction |
| `plots/` | Plotting code, grouped by report topic |
| `figures/` | The report’s PDF figures |
| `tables/` | Regenerated numerical tables |
| `tests/` | Simulator, inference and end-to-end training checks |
| `docs/` | Report mapping, model recipes, provenance and validation details |

[`report_manifest.json`](report_manifest.json) maps each report figure to its
output and regeneration command. [`docs/REPORT_GUIDE.md`](docs/REPORT_GUIDE.md)
explains which fits underlie each comparison.

## Fit a model

The supplied results make figure regeneration quick. A separate fitting command
simulates new training data, trains the flow, samples the posterior and scores
posterior predictions:

```bash
# Small execution check using five real events; not a scientific fit.
python -m models.train multivariate_gaussian --smoke

# Report-sized Gaussian joint model; use a GPU for practical runtimes.
python -m models.train multivariate_gaussian \
  --simulations 245760 --epochs 600 --device cuda --sim-device cuda

python -m models.train --help
```

Run `make smoke` to check all 12 supported model variants using small real-data
fits, posterior sampling and predictive scoring.

New fits write separately from the retained report evidence. Seeds are
configurable; retraining and predictive Monte Carlo need not reproduce the
printed numbers exactly. A short smoke run checks execution, not convergence or
predictive quality. See [`docs/MODELS.md`](docs/MODELS.md) for all report models
and the more expensive calibration and robustness workflows.

## Scientific context

Predictions are assessed on `log(count + 10)`. The data contain 170 earthquakes:
113 training and 57 held-out events. Mortality, displacement and building damage
are modelled jointly in the multivariate models. Event-total, polygon-equal and
event-equal polygon CRPS are distinct metrics.

The report includes unsuccessful robustness experiments. In particular, the
RNPE trace figure demonstrates failed mixing; those chains are not presented as
reliable posterior samples. Some figures combine independently fitted models,
while the principal numerical tables use a single fit. These distinctions and
the GBI temperature convention are recorded in the report guide.

Please cite the thesis and the underlying ODDRIN work when using these materials;
see [`CITATION.cff`](CITATION.cff) and [`docs/DATA.md`](docs/DATA.md).

## Share this project

The public repository is [bertie-castello/oddrin-npe-thesis](https://github.com/bertie-castello/oddrin-npe-thesis).
For a fixed version to reference in the thesis, use [v1.0.0](https://github.com/bertie-castello/oddrin-npe-thesis/releases/tag/v1.0.0).

Copy this entire directory, or produce an archive containing only its release
files:

```bash
python -m tools.export_release ../oddrin-npe-thesis.tar.gz
```

The export contains no Git history, local caches or legacy research directory.
