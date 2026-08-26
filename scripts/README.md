# Public entry points

Public runners are grouped by scientific role:

- `core_models/`: the four Gaussian/Student-t, univariate/multivariate models.
- `modifications/`: direct simulator changes such as GRF covariance, nugget,
  smooth MMI activation and reporting error. Every registered modification has
  a semantic `run_*.py` entry point; see its local README for the index.
- `alternative_strategies/`: RNPE, GBI, scoring-rule and Renyi inference.
- `releases/`: deterministic GitHub Release asset construction and verified
  downloading.

Repository-wide utilities provide one path for each shared task:

- `run_model.py`: compatibility wrapper for `oddrin-npe run`.
- `evaluate_models.py`: standardized metrics and comparison tables.
- `plot_models.py`: standardized model and cross-model figures.
- `organize_outputs.py`: categorized model views without data duplication.
- `build_provenance.py`: checksum-backed per-model historical result manifests.
- `verify_models.py`: every recipe/implementation plus optional seeded core
  simulator execution, with a consolidated verification report.
- `verify_banks.py`: bank chunk/schema checks and retained manifest hashes.
- `recover_gpu_banks.py`: dry-run-first, checksum-gated restoration of the five
  banks offloaded to the previous GPU host.
- `audit_registry.py`, `audit_scripts.py`, `check_project.py`: reproducibility
  and portability gates.
- `check_entrypoints.py`: initializes every registered implementation without
  starting training, catching stale imports after refactors.
- `execute_reproducibly.py`: shared RNG initialization used by model runners.
- `build_bank.py`: shared simulation-bank builder.
- `upload_pod.sh`, `download_pod.sh`: remote CUDA transfer helpers.

Phase-era implementations are frozen in `../legacy/`. New work must not create
another numbered phase script; add package code, a semantic runner and a model
registry entry instead.
