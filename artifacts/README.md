# Artifact layout

- `cache/local/`: local simulation banks, checkpoints, and cached data.
- `cache/cuda/`: CUDA-produced banks and checkpoints.
- `archives/`: pod transfers, result archives, and frozen baseline snapshots.
- `manifest.csv`: SHA-256 inventory of data and experiment artifacts.
- `manifest_summary.json`: manifest size and file-count summary.

The large contents are not tracked by Git. They are packaged into deterministic
GitHub Release assets defined by `release/assets.json`; every published asset
has a SHA-256 checksum in `artifact-manifest.json`. Recipients can also verify a
complete local tree with `python scripts/check_project.py --full-hash`.

Five broken simulation-bank symlinks were already present before the
reorganization (`simbank_multi`, `simbank_multi_t`, and three joint
nugget/hazard-sharing/range variants). Release construction fails until these
banks are recovered from the former GPU host or regenerated; they are never
silently omitted.
