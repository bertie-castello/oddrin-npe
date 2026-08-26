# Consolidated model comparison

`all_models.csv` is the one-row-per-registered-model comparison across the ABC
reference, univariate mortality models, and multivariate models. Where complete
predictive ensembles exist, metrics are recalculated by the same code on the
held-out split and `log(y+10)` scale. Older runs without compatible predictive
arrays retain their common historical scores or frozen current-split gate
metrics, with `metric_source` and `source_artifacts` identifying provenance.

Rows with `comparison_eligible=true` are the only like-for-like headline
comparison: they use evaluation protocol `mortality-v2-nonempty-polygons`, the
same 57 held-out event totals, and the same 579 structurally non-empty held-out
polygons. The comparison plots use only these rows. In particular, the ABC-SMC
row is regenerated from `data/reference/abc_smc_reference.rds` through the
fixed public Python mortality simulator; it is not copied from the older table
whose 649-polygon average included 70 structurally empty polygons. The ABC-SMC
posterior was conditioned jointly on mortality, displacement and building
damage, although the table scores its mortality marginal.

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
- `reproduction_audit.csv`: implementation, recipe, standardized-evidence and
  preserved-artifact provenance for every registered model.
- `execution_smoke_audit.csv`: deterministic recipe rendering, target
  initialization and exact seeded execution of the four core simulators.
- `simulation_bank_audit.csv`: chunk/schema/row integrity and restoration
  status for every retained simulation bank path.
- `script_inventory.csv`: role, registry mapping, SHA-256, and duplicate check
  for every script retained in the active source tree.
- `crosssplit_aggregates.csv`: multi-split compound score comparisons.
- `plots/`: common CRPS, coverage, and budget figures.

Definitions are in `src/oddrin_npe/core/evaluation.py`; regenerate and verify
everything with `make verify`.

The same headline row and a consistently formatted scorecard are also written
under each `outputs/models/<model-id>/` directory, including archived models
whose original predictive arrays are unavailable.
