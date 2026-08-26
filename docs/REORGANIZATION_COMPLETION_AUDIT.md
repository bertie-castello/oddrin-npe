# Historical first-pass reorganization audit

> Superseded by the standalone-package refactor begun on 2026-08-26. Counts
> and paths below describe commit `c58f2ee`, not the current public layout. The
> current architecture and verification commands are documented in
> `ARCHITECTURE.md` and the repository README.

Audit date: 2026-08-24. This document maps each requested outcome to current,
machine-checkable evidence. It distinguishes preserved historical artifacts
from the public execution layer.

| Requirement | Status | Evidence |
|---|---|---|
| Shared core modules | Pass | `shared/` contains 63 modules/files including `config.py`, `data.py`, `embedding.py`, simulators, flows, summaries, evaluation, and the model registry adapter. The `npe_oddrin` compatibility link preserves historical imports. |
| Portable local and GPU execution | Pass | `shared/config.py` has project-relative defaults and environment overrides; no active source contains a machine-specific absolute path. `scripts/run_model.py` exposes CPU/CUDA selection. All 18 registered runnable stages dry-run successfully, shell scripts pass `bash -n`, R scripts parse, and a clean staged checkout passes `check_project.py --portable` against external data/artifact paths. |
| No data/model/simulation/result loss | Pass | The pre-migration manifest contains 5,031 files and 7,632,668,000 bytes. Every translated target rehashed identically (zero missing, size, or SHA-256 failures). `artifacts/manifest.csv` inventories the current layout. Five already-broken cache symlinks are retained and explicitly reported. |
| Clarified, consistent model naming | Pass | `configs/models.json` registers 48 stable model ids: 1 reference, 36 univariate, and 11 multivariate. `scripts/run_model.py --list` is the public discovery surface. `model_registry_audit.csv` currently passes all 48 contracts (12 runnable, 36 artifact-only). |
| Keep repaired/runnable replications and stay DRY | Pass | `script_inventory.csv` classifies 155 scripts, with 12 public entry points, 10 registered model implementations, 120 frozen experiment scripts, and zero byte-identical duplicates in the active layer. Exact duplicate raw `sbi` snapshots are preserved only in the legacy artifact archive. Seed/budget replications remain where they carry distinct evidence. |
| Consolidated per-model outputs | Pass | `outputs/models/<model-id>/` exists for every registry id, with categorized plots, logs, metrics, metadata, posteriors, predictions, checkpoints, simulations, data, and other artifacts. `outputs/artifact_index.csv` maps 2,060 relative view links to their preserved sources; no model-view link is broken. |
| One plotting pipeline | Pass | `scripts/plot_models.py` generates the common CRPS, coverage, and budget plots; one common scorecard for all 48 models; and common predictive-check/PIT figures for all 18 models with compatible predictive ensembles. |
| Consistent comparison of univariate and multivariate models | Pass | `outputs/comparison/all_models.csv` has exactly one row for all 48 registered models and no unavailable metric-source rows. It is supplemented by every legacy run, Rényi sweep, GBI sweep, multivariate-by-impact result, phase-31 seed result, and cross-split aggregate. |
| Metric definitions | Pass | `outputs/comparison/metric_definitions.csv` defines CRPS variants, coverage/PIT, residuals, twCRPS, zero Brier, C/T/Z/S, dependence scores, gate deltas/intervals, and budget normalization. |
| Git repository | Pass | The repository is initialized on `main`; large runtime artifacts remain outside Git by design and are linked to SHA-256 manifests. Code, documentation, manifests, compact comparison tables, and plots are committed. |

## Native workbook packaging

The comparison is complete and usable as CSV spreadsheet tables. A native
multi-sheet `.xlsx` is not yet generated because the required
`@oai/artifact-tool` runtime and its loader are not available in this execution
environment. The spreadsheet workflow explicitly prohibits substituting a
different Excel-writing library. No scientific or tabular content is missing;
the remaining work is packaging the existing validated tables into one native
workbook once that runtime is exposed.

## Re-run the audit

```bash
make verify
.venv/bin/python scripts/check_project.py --full-hash
```

For a clean checkout with externally mounted runtime artifacts, set the path
variables in `.env.example` and use `make verify-portable`.
