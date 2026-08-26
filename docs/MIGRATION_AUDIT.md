# Standalone-package migration audit

This document records the preservation checks for the
`refactor/standalone-package` branch. It supersedes the earlier cleanup audit
for the current repository layout.

## Source and entry points

- Reusable code is installed from `src/oddrin_npe`.
- The public script tree contains semantic core-model, modification, strategy,
  evaluation, plotting and release entry points; it contains no phase-named
  executable.
- All 138 phase-era executable files remain under `legacy/` so historical
  commands and source-hash provenance remain inspectable.
- The registry contains 47 locally runnable model/result recipes. The ABC-SMC
  reference records its upstream ODDRIN repository, pinned commit and R entry
  point instead of pretending to be produced by this package.

## Artifact preservation

The initial migration hashed 5,031 files (7,632,668,000 bytes) before and after
the directory changes, with zero missing paths, byte mismatches or SHA-256
mismatches. The input evidence is `artifacts/pre_migration_manifest.json`.

The subsequent flat-output cleanup moved historical results beneath
`outputs/legacy/` without conversion. Before replacing the artifact manifest,
all 2,327 relocated files (2,083,527,712 bytes) were compared with the prior
Git manifest: every file resolved at its new path and every SHA-256 digest
matched.

The regenerated manifest covers 5,127 canonical files and 7,688,546,969 bytes.
Generated model views under `outputs/models/` are excluded to avoid counting
symlinked artifacts twice; new `runs/*/artifacts` files are included because
they are canonical outputs.

Five simulation-bank links already pointed to unavailable storage on the prior
GPU host and are preserved, not silently removed:

- `simbank_multi`
- `simbank_multi_t`
- `simbank_phase30_joint_nugget_t`
- `simbank_phase30_joint_hazardshare_t`
- `simbank_phase30_joint_range_t`

Release construction fails closed until those directories are recovered or
regenerated and placed under `artifacts/cache/local/`.

## Verification

- 183 CPU unit/regression tests pass with the local artifact set.
- All 47 local registry recipes render successfully through the shared dry-run
  launcher.
- Registry audit: 48/48 rows pass; 47 are locally runnable and one is a pinned
  upstream reference.
- Active script audit: no byte-identical active duplicates.
- Full SHA-256 verification passes for all files in the regenerated manifest.

No GitHub remote is configured for this repository at the time of this audit;
no source or release asset has been published.
