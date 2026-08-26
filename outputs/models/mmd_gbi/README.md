# MMD GBI

- Stable id: `mmd_gbi`
- Scope: `univariate`
- Family: `generalised Bayes`
- Scientific status: `rejected`
- Parameters: `12`
- Simulation budget: `122880`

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

- plots: 22
- logs: 0
- metrics: 10
- metadata: 0
- posteriors: 6
- predictions: 10
- checkpoints: 4
- simulations: 0
- data: 4
- other: 0
