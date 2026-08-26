# ABC-SMC reference

- Stable id: `abc_smc`
- Scope: `reference`
- Family: `ABC-SMC`
- Scientific status: `reference`
- Parameters: `19`
- Simulation budget: `2500000`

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
- metrics: 1
- metadata: 0
- posteriors: 0
- predictions: 0
- checkpoints: 0
- simulations: 0
- data: 0
- other: 0

## Notes

Scoring-rule ABC-SMC reference from the ODDRIN thesis.
