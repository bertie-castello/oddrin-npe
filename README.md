# Robust NPE for ODDRIN earthquake mortality

This repository contains the portable, mortality-first neural posterior
estimation project for ODDRIN. The retained model is the ordinary Student-t
NPE; rejected, diagnostic, and multivariate iterations remain registered and
their artifacts are preserved for reproducibility.

## Start here

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .

make list       # stable model ids and runnable stages
make verify     # paths, imports, registry, outputs, and symlinks
make evaluate   # one mortality scoring pipeline for every registered model
make plots      # the single standardized plotting pipeline
make audit      # verify all model/runner/artifact contracts
```

Run the selected mortality model locally:

```bash
.venv/bin/python scripts/run_model.py student_t_npe --device cpu --stage all
```

On a CUDA host, use the same entry point:

```bash
.venv/bin/python scripts/device_check.py --device cuda --draws 2000
.venv/bin/python scripts/run_model.py student_t_npe --device cuda --stage all
```

`--device auto` selects CUDA when available. Apple MPS can train the flow, but
the mortality simulator itself must use CPU because PyTorch does not implement
the required binomial/Poisson operations on MPS.

## Layout

```text
shared/                    reusable package: config, data, simulator,
                           summaries, embeddings, flows, evaluation, registry
configs/models.json        stable model catalogue and runnable commands
scripts/run_model.py       public model launcher for local and CUDA runs
scripts/evaluate_models.py one comparison/evaluation pipeline
scripts/plot_models.py     one standardized plotting pipeline
scripts/organize_outputs.py model-centric, categorized artifact views
data/                      raw, processed, and reference inputs
artifacts/                 caches, simulation banks, and historical archives
outputs/models/<model>/    plots/logs/metrics/predictions/etc. by model
outputs/comparison/        consolidated model tables and common plots
docs/                      findings, decisions, handovers, and operations
tests/                     simulator and inference regression tests
```

The `npe_oddrin` name is a compatibility symlink to `shared`, so historical
imports continue to work. Likewise, legacy data/cache names are symlinks into
the new layout. No artifact is duplicated or deleted by the organizer: model
folders contain relative links back to preserved source artifacts, indexed in
[`outputs/artifact_index.csv`](outputs/artifact_index.csv).

Every registered model receives the same `standardized_metrics.csv` and
`scorecard.png`. Models with compatible saved predictive ensembles additionally
receive the same predictive-check and randomized-PIT plots. The registry audit
is written to `outputs/comparison/model_registry_audit.csv`.

## Portable paths

All active code uses project-relative defaults. Copy [`.env.example`](.env.example)
when a scheduler or shared server stores data and artifacts separately:

```bash
export ODDRIN_PROJECT_ROOT=/path/to/NPE
export ODDRIN_DATA_DIR=/path/to/oddrin-data
export ODDRIN_ARTIFACT_DIR=/path/to/artifacts
export ODDRIN_CACHE_DIR=/path/to/cache
export ODDRIN_OUTPUT_DIR=/path/to/outputs
export ODDRIN_MODEL_OUTPUT_DIR=/path/to/outputs/models
export ODDRIN_COMPARISON_DIR=/path/to/outputs/comparison
export ODDRIN_SIM_DEVICE=cuda
export ODDRIN_TRAIN_DEVICE=cuda
```

For a clean Git checkout backed by separately shared data/artifact directories,
set those variables and run `make verify-portable`. For remote CUDA transfer,
use `scripts/upload_pod.sh` and `scripts/download_pod.sh`; both derive the local
checkout path automatically and use the same canonical directory layout.

Do not mix CPU- and CUDA-generated chunks inside one simulation bank. CUDA and
CPU banks are statistically equivalent but not bit-identical for a fixed seed.

## Models, outputs, and comparisons

`configs/models.json` is the authoritative map from stable model ids to legacy
artifact names, scientific status, budget, implementation, and runnable stages.
Use `scripts/run_model.py --list` rather than guessing phase-numbered filenames.

New compatible runners write to `outputs/models/<model>/raw`; phase-31 wrappers
retain the historical flat output root because their frozen provenance checks
compare multiple seed artifacts there. `make catalog` safely rebuilds all
categorized model views.

The main comparison is
[`outputs/comparison/all_models.csv`](outputs/comparison/all_models.csv), with
metric definitions in
[`outputs/comparison/metric_definitions.csv`](outputs/comparison/metric_definitions.csv).
Detailed tables retain every Rényi/GBI sweep, multivariate impact, seed audit,
and cross-split run. See [`outputs/comparison/README.md`](outputs/comparison/README.md).

## Reproducibility and provenance

Phase-numbered experiment scripts are preserved because completed run metadata
records their source hashes. The small public layer above provides consistent
naming and DRY evaluation without invalidating those records. Historical raw
baseline scripts with machine-specific paths live under
`artifacts/archives/legacy_baselines`; canonical active baselines are the phase
scripts in `scripts/`.

The post-migration SHA-256 inventory is `artifacts/manifest.csv`. The migration
was also checked against a pre-migration manifest: all 5,031 tracked data,
model, simulation, and result files matched byte for byte.

Scientific conclusions and evidence are indexed in
[`docs/MODEL_SELECTION_FINAL.md`](docs/MODEL_SELECTION_FINAL.md), with the full
chronology in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) and
[`docs/PHASE_LOG.md`](docs/PHASE_LOG.md).
