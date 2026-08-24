# Script entry points

Use these stable public commands:

- `run_model.py`: list or run registered model iterations on CPU/CUDA.
- `evaluate_models.py`: apply common mortality metrics and assemble comparison
  tables for univariate and multivariate models.
- `plot_models.py`: build all common comparison, predictive-check, and PIT
  figures.
- `organize_outputs.py`: rebuild model-centric categorized views using symlinks.
- `audit_registry.py`: prove each registered model has a valid runner/artifact
  contract, comparison row, and navigable model directory.
- `audit_scripts.py`: classify public, registered, and frozen scripts and reject
  byte-identical duplicates in the active layer.
- `inventory_artifacts.py`: generate the data/artifact SHA-256 manifest.
- `check_project.py`: validate portability and repository integrity.

The remaining `phase*.py`, `run_phase*.sh`, and R files are frozen experiment
implementations. Their phase names are retained because output metadata records
source hashes and completed runs depend on those names. `configs/models.json`
maps those implementations and artifacts to stable, descriptive model ids.
