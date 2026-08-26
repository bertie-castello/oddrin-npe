# Output layout

- `models/<model-id>/`: navigable model views split into `plots`, `logs`,
  `metrics`, `metadata`, `posteriors`, `predictions`, `checkpoints`,
  `simulations`, `data`, and `other`.
- `comparison/`: consolidated model tables, metric definitions, and plots.
- `artifact_index.csv`: map from every model view back to its preserved source.
- `legacy_cuda/`: preserved outputs originally produced in the CUDA tree.
- Flat `phase*` files/directories: immutable historical source artifacts.

Category entries are relative symlinks, not copies. New portable runners write
actual files to `models/<model-id>/runs/<run-id>/artifacts`, with a sibling
`run.json` reproducibility manifest and `logs/pipeline.log`. Re-run
`python scripts/organize_outputs.py` after importing old pod results.

The unified evaluator writes `metrics/standardized_metrics.csv` for every
registered model. The unified plotter writes `plots/standardized/scorecard.png`
for every model and, where compatible predictive ensembles exist, common
predictive-check and randomized-PIT figures alongside it.
`metadata/provenance.json` binds each model's recipe and implementation hash to
the manifest-backed historical artifacts represented by its generated views.
