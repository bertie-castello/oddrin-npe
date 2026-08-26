# Architecture

The companion package separates three scientific axes that were intertwined in
the original phase scripts.

## Core model

`oddrin_npe.models` defines four simulator/prior combinations:

- univariate Gaussian;
- univariate Student-t;
- multivariate Gaussian;
- multivariate Student-t.

These definitions know nothing about the inference strategy. Each exposes a
prior factory, simulator factory, parameter names and whether joint-impact data
are required.

## Model modification

`oddrin_npe.modifications` contains changes to the generative model: GRF
covariance/range, nuggets, hazard sharing, nonlinear or smooth MMI response,
nonstationary variance, reporting error, ShakeMap uncertainty and separate tail
indices. A modification explains simulator misspecification; it is not an
inference algorithm.

## Inference strategy

`oddrin_npe.strategies` contains ordinary NPE, RNPE summary denoising,
generalised Bayes, scoring-rule flows, MMD, Renyi and preconditioned NPE. A
strategy can be applied to a compatible core model or modified simulator.

## Pipelines

Public runners call shared pipeline code and registry commands. Every run
records its exact command sequence, Git commit, registry hash, seed, simulation
budget, devices and package versions in `run.json`. Evaluation and plotting are
centralized so metric definitions and useful figures remain identical across
models.

For outputs created before `run.json` existed, each model directory contains a
checksum-backed `metadata/provenance.json`. The consolidated reproduction and
bounded execution audits live beside the comparison tables. This makes the
relationship between old evidence and current semantic entry points explicit
without modifying historical checkpoints or predictions.

The executable registry is complete by contract: 47 companion-package models
have local commands, while the ABC-SMC reference records its pinned upstream
ODDRIN repository, commit and R entry point. The registry audit fails if a
future row has neither form of reproduction recipe.

## Compatibility boundary

`oddrin_npe._legacy` and the `npe_oddrin` namespace preserve old imports.
Top-level `legacy/` preserves the phase-era executable scripts. Neither is a
template for new code. Once all historical source-hash consumers use package
module paths, the root compatibility link can be retired in a future major
release.
