# Consolidated model comparison

`all_models.csv` is the one-row-per-registered-model comparison across the ABC
reference, univariate mortality models, and multivariate models. Where complete
predictive ensembles exist, metrics are recalculated by the same code on the
held-out split and `log(y+10)` scale. Older runs without compatible predictive
arrays retain their common historical scores or frozen current-split gate
metrics, with `metric_source` and `source_artifacts` identifying provenance.

Supporting tables:

- `metric_definitions.csv`: definition and optimization direction of every
  headline metric.
- `legacy_model_runs.csv`: every row in the earlier common comparison.
- `renyi_sweep.csv`: every Rényi alpha/simulator combination.
- `method_sweeps.csv`: ACE and MMD posterior-bootstrap hyperparameter sweeps.
- `multivariate_by_impact.csv`: mortality, displacement, and building results
  by aggregation level.
- `phase31_seed_audit.csv`: all phase-31 seed-level candidates.
- `model_registry_audit.csv`: runner, predictive-artifact, comparison, and
  categorized-output checks for all registered model ids.
- `script_inventory.csv`: role, registry mapping, SHA-256, and duplicate check
  for every script retained in the active source tree.
- `crosssplit_aggregates.csv`: multi-split compound score comparisons.
- `plots/`: common CRPS, coverage, and budget figures.

Definitions are in `src/oddrin_npe/core/evaluation.py`; regenerate everything with
`make evaluate && make plots`.

The same headline row and a consistently formatted scorecard are also written
under each `outputs/models/<model-id>/` directory, including archived models
whose original predictive arrays are unavailable.
