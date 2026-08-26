# Standalone-package migration audit

This document records the preservation checks for the standalone-package
migration now published from the `main` branch. It supersedes the earlier
cleanup audit for the current repository layout.

## Source and entry points

- Reusable code is installed from `src/oddrin_npe`.
- The public script tree contains semantic core-model, modification, strategy,
  evaluation, plotting and release entry points; it contains no phase-named
  executable.
- All 139 phase-era executable files remain under `legacy/` so historical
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

The complete regenerated manifest covers 6,454 canonical files and
19,686,153,590 bytes.
Generated model views under `outputs/models/` are excluded to avoid counting
symlinked artifacts twice; new `runs/*/artifacts` files are included because
they are canonical outputs.

The model catalog has 2,060 unique model/view mappings to 2,060 canonical
sources. Every one of the 48 model directories also carries a compact
checksum-backed provenance record, standardized metric row and scorecard in
Git. Historical binaries remain in the Release asset plan rather than being
duplicated in Git history.

Five simulation-bank links pointed to ephemeral storage that was no longer
present after the prior GPU host restarted:

- `simbank_multi`
- `simbank_multi_t`
- `simbank_phase30_joint_nugget_t`
- `simbank_phase30_joint_hazardshare_t`
- `simbank_phase30_joint_range_t`

They were regenerated on 26 August 2026 with the frozen source, data layout,
seeds, batch sizes, Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8 and the same
RTX 4090 GPU model. The restarted host kernel was `6.8.0-107` rather than the
recorded `6.8.0-106`; no other recorded environment field differed. The three
joint-model banks reproduce their retained per-chunk manifests exactly. The
two older multivariate banks had no retained per-chunk manifest, so the audit
can establish their complete deterministic recipe, contiguous layout, tensor
schema and row count, but does not claim byte identity with the lost copies.

The bank audit now passes all 13 bank paths: 2,280 chunks, 1,167,360 rows and
14,765,574,120 bytes, with zero missing or failed banks. The artifact manifest
independently stores SHA-256 for every bank chunk.

## Verification

- 197 CPU unit/regression tests pass with the complete local artifact set.
- All 47 local registry recipes render successfully through the shared dry-run
  launcher.
- All 30 unique referenced implementation targets initialize successfully.
- Exact fixed-seed execution replay passes for the univariate Gaussian,
  univariate Student-t, multivariate Gaussian and multivariate Student-t core
  simulators on the retained test split.
- Registry audit: 48/48 rows pass; 47 are locally runnable and one is a pinned
  upstream reference.
- Active script audit: no byte-identical active duplicates.
- Full SHA-256 verification passes for all files in the regenerated manifest.
- A clean source-only checkout passes its portability audit, verifies all 48
  model contracts, builds a wheel and imports both the public and compatibility
  namespaces from that wheel.

The source is published privately at `bertie-castello/oddrin-npe`. Large
artifacts are published separately in the checksum-verified
`artifacts-v0.2.0` GitHub Release so Git history remains usable.
