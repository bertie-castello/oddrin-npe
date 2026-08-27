# ODDRIN NPE

`oddrin-npe` is the standalone Python companion to ODDRIN for neural posterior
estimation of earthquake mortality and joint impacts. It contains corrected
Gaussian and Student-t simulators, robust inference strategies, model-level
misspecification experiments, and one evaluation/plotting pipeline.

The package is designed to run unchanged on a CPU laptop or a CUDA host. Paths,
devices, seeds and simulation budgets are configuration values; source files do
not contain machine-specific project paths.

## Installation

```bash
git clone https://github.com/bertie-castello/oddrin-npe.git
cd oddrin-npe
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

`requirements-lock.txt` records the exact macOS/Python 3.13 environment used
for the local regression audit. `requirements-gpu-cu128.txt` reconstructs the
Python 3.12.3/PyTorch 2.8.0+cu128/CUDA 12.8 identity recorded by the production
artifacts and pins the remaining direct dependencies to audited versions.
Every run records its OS, dependency versions, deterministic-process settings,
dependency-file hashes, and entry-point source hashes in `run.json`.

Validate a source-only checkout before downloading large artifacts:

```bash
.venv/bin/python scripts/check_project.py --source-only
.venv/bin/python scripts/check_entrypoints.py
.venv/bin/python scripts/verify_models.py
.venv/bin/oddrin-npe list models
```

Large simulation banks, trained networks and predictive artifacts are supplied
as checksum-verified GitHub Release assets. After a release is published:

```bash
.venv/bin/python scripts/releases/fetch_assets.py \
  --repository bertie-castello/oddrin-npe \
  --group simulation_banks \
  --group trained_models \
  --group results \
  --group input_data

# Rebuild model views and verify the restored artifact tree.
make verify
```

## Public model interface

The four core models are independent of the inference strategy applied to them:

```text
univariate_gaussian
univariate_student_t
multivariate_gaussian
multivariate_student_t
```

Run them through semantic entry points:

```bash
python scripts/core_models/run_univariate_student_t.py \
  --stage all --device cpu --seed 31

python scripts/core_models/run_multivariate_student_t.py \
  --stage all --device cuda --seed 31
```

Model mechanisms live under `scripts/modifications/`, including the
physical-distance exponential and Matern GRFs, a Matern nugget, smooth MMI
activation and reporting contamination. RNPE, GBI, scoring-rule inference and
Renyi NPE runners live under `scripts/alternative_strategies/`.

The equivalent general launcher is:

```bash
oddrin-npe run MODEL --stage all --device cpu|cuda --seed 31
```

Apple MPS can train flows, but the simulator uses CPU locally because the
required count distributions are not fully implemented on MPS.

## Package architecture

```text
src/oddrin_npe/
├── core/                  configuration, data, summaries, embeddings, flows,
│                          priors, evaluation and model registry
├── simulation/            GRF, mortality, multivariate and robust simulators
├── models/                four canonical model definitions
├── benchmarks/            controlled core-model/encoder/budget comparisons
├── modifications/         direct simulator/misspecification mechanisms
├── strategies/            NPE, RNPE, GBI and alternative inference methods
├── pipelines/             run orchestration and reproducibility manifests
└── _legacy/               internal compatibility modules

scripts/
├── core_models/           supported core-model entry points
├── modifications/         supported model-mechanism entry points
├── alternative_strategies/ supported inference-strategy entry points
└── releases/              GitHub Release build/download tooling

legacy/                    frozen phase-era research entry points
configs/models.json        model/result registry and exact reproduction commands
tests/                     synthetic, regression and package-contract tests
outputs/models/            model-centric runs and categorized result views
outputs/comparison/        consolidated metrics, definitions and figures
release/                   versioned GitHub Release asset specification
```

The distribution is installed as `oddrin-npe` and imported as `oddrin_npe`.
The historical `npe_oddrin` namespace remains available for old scripts and
checkpoint provenance, but is not the public API.

## Reproducible runs and outputs

New runs write to:

```text
outputs/models/<registry-id>/runs/<run-id>/
├── run.json               commands, seed, devices, budget, Git commit and hashes
├── logs/pipeline.log
└── artifacts/             checkpoints, posteriors and predictive outputs
```

`scripts/organize_outputs.py` builds categorized, model-centric views without
copying or deleting the historical artifacts. `scripts/evaluate_models.py` and
`scripts/plot_models.py` are the only supported comparison and plotting
pipelines:

```bash
make evaluate
make plots
make audit
```

`scripts/build_provenance.py` writes
`outputs/models/<model-id>/metadata/provenance.json` for every model. These
records bind each reproduction recipe and implementation hash to every
preserved result through `artifacts/manifest.csv`; the consolidated audit is
`outputs/comparison/reproduction_audit.csv`.

`scripts/verify_models.py` deterministically renders every recipe, initializes
all referenced implementations, and can execute exact seeded replays of the
four core simulators using `--simulate-core`. Its checked report is
`outputs/comparison/execution_smoke_audit.csv`; it explicitly distinguishes
bounded smoke verification from a full-budget retraining campaign.
`scripts/verify_banks.py` separately checks contiguous chunk layout and any
retained per-chunk checksums. The complete audit covers all 13 banks (2,280
chunks and 1,167,360 simulation rows); use `--full-hash` for byte-level checks.

The consolidated comparison is
[`outputs/comparison/all_models.csv`](outputs/comparison/all_models.csv), with
definitions in
[`outputs/comparison/metric_definitions.csv`](outputs/comparison/metric_definitions.csv).

For a controlled seed-level comparison of the four core models, both joint
encoders, and simulation-bank sizes through 524,288, use:

```bash
python scripts/benchmark_core_models.py \
  --seed 0 --sim-device cuda --train-device cuda
```

The resumable command writes one directory per fit plus a wide CRPS table and
one common figure. Confirmatory seeds can be consolidated into seed means,
initialization SDs, and equal-weight predictive ensembles with:

```bash
python scripts/summarize_core_model_seeds.py
```

The checked comparison is
[`outputs/comparison/core_model_benchmark_all_seeds.csv`](outputs/comparison/core_model_benchmark_all_seeds.csv).
See [the core benchmark protocol](docs/CORE_MODEL_BENCHMARK.md) for the exact
matrix, output schema, and interpretation.

## Configuration

Project-relative defaults work in an ordinary checkout. Environment variables
can place data and outputs on attached storage without editing code:

```bash
export ODDRIN_PROJECT_ROOT=/path/to/oddrin-npe
export ODDRIN_DATA_DIR=/path/to/data
export ODDRIN_ARTIFACT_DIR=/path/to/artifacts
export ODDRIN_CACHE_DIR=/path/to/cache
export ODDRIN_OUTPUT_DIR=/path/to/outputs
export ODDRIN_SIM_DEVICE=cuda
export ODDRIN_TRAIN_DEVICE=cuda
```

Do not combine CPU- and CUDA-generated chunks in one bank. They are
distributionally equivalent but not bit-identical at a fixed seed.

## Historical experiments

Phase-named scripts are preserved under [`legacy/`](legacy/) so every existing
result retains a traceable implementation. They are not public entry points and
should not be copied when adding a new model. New model behavior belongs in the
package, with a thin semantic runner and a registry entry.

The artifact inventory is `artifacts/manifest.csv`. The original migration
verified all 5,031 pre-existing data/model/result files byte-for-byte; the
complete inventory now covers 6,454 canonical files. Release preparation fails
closed if any declared bank is missing.

See [the architecture guide](docs/ARCHITECTURE.md),
[reproducibility contract](docs/REPRODUCIBILITY.md),
[model-selection evidence](docs/MODEL_SELECTION_FINAL.md), and
[remote GPU instructions](docs/operations/REMOTE_GPU.md).
