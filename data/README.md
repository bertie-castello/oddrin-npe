# Data layout

- `processed/oddrin/`: canonical feather/JSON inputs used by `shared.data`.
- `raw/event_objects/`: original exported event objects.
- `reference/abc_smc_reference.rds`: ABC-SMC reference posterior.

These files are intentionally excluded from Git because of their size. Their
paths, sizes, and SHA-256 hashes are recorded in `artifacts/manifest.csv`.
Legacy root names are compatibility symlinks; new code should use this layout
or the `ODDRIN_DATA_DIR` and `ODDRIN_ABCSMC_FILE` environment variables.
