# Positive-count polygon reporting

- Stable id: `polygon_reporting`
- Scope: `univariate`
- Family: `observation-error NPE`
- Scientific status: `exploratory`
- Parameters: `14`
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
- logs: 2
- metrics: 40
- metadata: 22
- posteriors: 21
- predictions: 0
- checkpoints: 21
- simulations: 0
- data: 0
- other: 0

## Notes

Direct predictive-count files are retained inside the pod-result archive; the extracted comparison uses frozen current-split gate metrics.
