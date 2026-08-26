# Student-t mortality NPE

- Stable id: `student_t_npe`
- Scope: `univariate`
- Family: `heavy-tailed latent-error NPE`
- Scientific status: `selected`
- Parameters: `13`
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

- plots: 14
- logs: 4
- metrics: 9
- metadata: 5
- posteriors: 10
- predictions: 19
- checkpoints: 5
- simulations: 3
- data: 2
- other: 0

## Notes

Primary retained mortality model; report seed variation.
