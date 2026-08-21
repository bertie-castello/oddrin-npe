# Artifact layout

- `cache/local/`: local simulation banks, checkpoints, and cached data.
- `cache/cuda/`: CUDA-produced banks and checkpoints.
- `archives/`: pod transfers, result archives, and frozen baseline snapshots.
- `manifest.csv`: SHA-256 inventory of data and experiment artifacts.
- `manifest_summary.json`: manifest size and file-count summary.

The large contents are not tracked by Git. Keep the manifest beside any shared
artifact bundle so recipients can verify it with
`python scripts/check_project.py --full-hash`.

Five broken simulation-bank symlinks were already present before the
reorganization (`simbank_multi`, `simbank_multi_t`, and three phase-30 joint
variants). They are preserved as provenance and reported as warnings; valid
banks and all material files remain intact.
