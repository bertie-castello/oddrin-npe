# GitHub Release assets

Large simulation banks, trained networks and predictive artifacts are kept out
of Git history. `assets.json` is the versioned source specification used to
build deterministic archives and `artifact-manifest.json` is uploaded beside
those archives in the GitHub Release.

Preview the complete release plan:

```bash
python scripts/releases/build_assets.py --dry-run
```

Build assets only after every declared source is present:

```bash
python scripts/releases/build_assets.py
```

Publish after authenticating the GitHub CLI:

```bash
python scripts/releases/publish_assets.py --repository OWNER/oddrin-npe
```

Existing releases are immutable by default; replacing their assets requires an
explicit `--replace` flag.

Download a published group from a clean checkout:

```bash
python scripts/releases/fetch_assets.py \
  --repository OWNER/oddrin-npe \
  --group simulation_banks
```

The fetcher verifies SHA-256 checksums before extraction and rejects unsafe
archive paths and links. `release/dist/` and `release/downloads/` are ignored.
