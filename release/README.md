# GitHub Release assets

Large simulation banks, trained networks and predictive artifacts are kept out
of Git history. `assets.json` is the versioned source specification used to
build deterministic archives and `artifact-manifest.json` is uploaded beside
those archives in the GitHub Release.

Preview the complete release plan:

```bash
python scripts/releases/build_assets.py --dry-run
```

While an offloaded source is unavailable, inspect the partial plan with
`--dry-run --allow-missing`. That flag is rejected for real builds, so an
incomplete asset set cannot be created accidentally.

Build assets only after every declared source is present:

```bash
python scripts/releases/build_assets.py
```

Large bank directories are split deterministically at 1.5 GB of uncompressed
input per archive, keeping every uploaded file below GitHub's per-asset limit.
All numbered parts extract into the same canonical project-relative paths.

Publish after authenticating the GitHub CLI:

```bash
python scripts/releases/publish_assets.py --repository bertie-castello/oddrin-npe
```

Existing releases are immutable by default; replacing their assets requires an
explicit `--replace` flag.

Download a published group from a clean checkout:

```bash
python scripts/releases/fetch_assets.py \
  --repository bertie-castello/oddrin-npe \
  --group simulation_banks \
  --group trained_models \
  --group results \
  --group input_data
make verify
```

The fetcher verifies SHA-256 checksums before extraction and rejects unsafe
archive paths and links. It uses the authenticated GitHub CLI when available,
which is required while the repository is private; `GH_TOKEN` or
`GITHUB_TOKEN` is the HTTP fallback. `release/dist/` and
`release/downloads/` are ignored.
