# Separate event/local impact correlations

- Stable id: `separate_impact_correlations`
- Scope: `multivariate`
- Family: `joint-impact spatial NPE`
- Scientific status: `rejected`
- Parameters: `21`
- Simulation budget: `61440`

This directory is a categorized view over preserved artifacts. Files in
the category folders are relative symlinks; original files are not copied
or removed. New runs write to `runs/<run-id>/artifacts/` and are
catalogued here afterwards with a sibling `run.json` manifest.

## Standardized results

- `metadata/provenance.json`: reproduction recipe, implementation hash,
  and checksum-backed inventory of every preserved artifact for this model.
- `metrics/standardized_metrics.csv`: common comparison row.
- `plots/standardized/scorecard.png`: common score/coverage summary.
- `plots/standardized/predictive_check.png`: available when a compatible
  predictive ensemble is preserved.
- `plots/standardized/pit_histograms.png`: available when a compatible
  predictive ensemble is preserved.

## Artifact counts

- plots: 2
- logs: 0
- metrics: 6
- metadata: 8
- posteriors: 6
- predictions: 0
- checkpoints: 6
- simulations: 3
- data: 0
- other: 0
