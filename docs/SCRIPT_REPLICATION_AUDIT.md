# Historical script and replication audit

> Superseded by the 2026-08-26 move of phase-era scripts into `legacy/` and the
> semantic public runners under `scripts/`. The historical counts below are
> retained as migration evidence.

The public execution surface is intentionally small: model selection and
staging go through `scripts/run_model.py` and `configs/models.json`; common
evaluation, plotting, cataloguing, and verification each have one entry point.
`outputs/comparison/script_inventory.csv` classifies every remaining script and
records its SHA-256 hash and registry mappings.

The phase-numbered files are retained as frozen experiment implementations,
not presented as competing public entry points. Completed metadata and release
gates record their source hashes, so moving or rewriting them would weaken the
existing provenance. The registry assigns each model a stable descriptive id,
scientific status, canonical implementation when runnable, and artifact-only
status otherwise.

The only byte-identical model scripts found during the original migration were
the two raw `sbi_totalImpact_corrErrors_approx` snapshots. They were removed
from the active source tree and preserved under
`artifacts/archives/legacy_baselines`; neither is a canonical runner. No active
public/support/registered script is byte-identical to another after the
reorganization.

Replicates are retained when they provide real seed, budget, or model evidence:

- the ordinary Student-t NPE is the selected model;
- its three-seed ensemble is a separate control, not a duplicate runner;
- 245k multivariate fits are retained as budget diagnostics;
- phase-31 seed artifacts remain in the seed audit;
- invalid RNPE runs remain artifact-only so failed convergence evidence is not
  erased or accidentally promoted.

Run `make audit` to rebuild and validate both the script inventory and the
48-model registry audit.
