# Zero-hurdle Student-t NPE

- Stable id: `zero_hurdle_student_t`
- Scope: `univariate`
- Family: `occurrence/severity NPE`
- Scientific status: `diagnostic`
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

- plots: 12
- logs: 0
- metrics: 30
- metadata: 0
- posteriors: 6
- predictions: 12
- checkpoints: 8
- simulations: 0
- data: 2
- other: 0

## Notes

Standardized comparison uses the complete seed-17 summary run; seed sensitivity is retained in the audit tables.
