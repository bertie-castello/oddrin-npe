"""Known-probability, common-cell Phase-18 rescue for Phase 24.

``p0`` is a fixed model setting, never an inferred parameter.  The posterior
therefore remains 13-dimensional Student-t NPE, while the known value is
appended to the mask-aware observation context.  The only authorised values
are the frozen grid ``(0, .05, .10, .20)`` and zero is the exact identity
fallback.

The saved Student bank is transformed without reconstructing or re-logging
untouched counts.  This matters because float32 ``log(count + 10)`` cannot be
inverted exactly above 2**24.  Rescue changes only base-zero events: output
logs are cloned and only known zero-to-one event/polygon coordinates are
written.  All other stored floats remain bit-identical.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .calpit import EventLOOFirewall, file_sha256
from .config import LOG_OFFSET
from .eventmask import (
    EventMaskEmbedding, _rank_gate, exact_half_mask_schedule, sha256_array,
    student_bounds,
)
from .flows import NSF, ParamTransform
from .rescue18 import (
    RescueDesign, apply_rescue_counts, augment_log_counts, counts_from_log,
    rescue_probability,
)


P0_GRID = (0.0, 0.05, 0.10, 0.20)
P0_GRID_ARRAY = np.asarray(P0_GRID, dtype=np.float64)
P0_CONTEXT_MEAN = float(P0_GRID_ARRAY.mean())
P0_CONTEXT_STD = float(P0_GRID_ARRAY.std())
SCHEMA_VERSION = 1
MIN_VALIDATION_IMPROVEMENT = 1e-4
MIN_CONTEXT_NLL_MARGIN = 1e-2


def validate_p0_grid(value) -> torch.Tensor:
    """Return the exact frozen grid, rejecting reordered/nearby values."""

    raw = torch.as_tensor(value, device="cpu").reshape(-1)
    if not raw.dtype.is_floating_point:
        raw = raw.to(torch.float64)
    expected_raw = torch.tensor(P0_GRID, dtype=raw.dtype)
    if not torch.equal(raw, expected_raw):
        raise ValueError(f"p0 grid must be exactly {P0_GRID}; got {raw.tolist()}")
    return torch.tensor(P0_GRID, dtype=torch.float64)


class KnownP0Embedding(nn.Module):
    """Reviewed event-mask hierarchy plus one standardized known-p0 scalar."""

    def __init__(
            self, events: Sequence, subset: str = "Train",
            base_d_ctx: int = 128,
    ) -> None:
        super().__init__()
        self.base = EventMaskEmbedding(
            events, subset=subset, d_out=int(base_d_ctx))
        self.base_d_ctx = int(base_d_ctx)
        self.d_out = self.base_d_ctx + 1
        # Frozen grid moments, not fitted real-data moments.  Buffers make the
        # convention checkpoint-visible and device-safe.
        self.register_buffer(
            "p0_mean", torch.tensor(P0_CONTEXT_MEAN, dtype=torch.float32))
        self.register_buffer(
            "p0_std", torch.tensor(P0_CONTEXT_STD, dtype=torch.float32))

    def set_standardisation(
            self, polygon_x: torch.Tensor, event_x: torch.Tensor,
            p0: torch.Tensor,
    ) -> None:
        self.base.set_standardisation(polygon_x, event_x)
        raw = torch.as_tensor(p0, device="cpu").reshape(-1)
        observed = torch.sort(torch.unique(raw)).values
        expected = torch.tensor(P0_GRID, dtype=observed.dtype)
        if not torch.equal(observed, expected):
            raise ValueError(
                "simulation-training rows must contain every frozen p0 grid value")

    def forward(
            self, polygon_x: torch.Tensor, event_x: torch.Tensor,
            observed_event: torch.Tensor, p0,
    ) -> torch.Tensor:
        context = self.base(polygon_x, event_x, observed_event)
        value = torch.as_tensor(
            p0, dtype=context.dtype, device=context.device).reshape(-1)
        if len(value) == 1 and len(context) != 1:
            value = value.expand(len(context))
        if value.shape != (len(context),):
            raise ValueError("p0 needs one known value per conditioning row")
        if not bool(torch.isfinite(value).all()) \
                or bool(((value < 0) | (value > 1)).any()):
            raise ValueError("known p0 values must be finite and in [0,1]")
        authorised = torch.tensor(
            P0_GRID, dtype=value.dtype, device=value.device)
        if not bool((value[:, None] == authorised[None, :]).any(1).all()):
            raise ValueError(
                f"known p0 must be one of the frozen grid values {P0_GRID}")
        standardized = (value - self.p0_mean) / self.p0_std
        return torch.cat((context, standardized[:, None]), dim=1)


class KnownP0EventMaskNPE(nn.Module):
    """13-D Student-t posterior conditioned on outcomes, mask, and known p0."""

    def __init__(
            self, events: Sequence, subset: str = "Train", d_ctx: int = 129,
            n_layers: int = 8, n_bins: int = 8, hidden: int = 128,
            dim: int = 13, transform: ParamTransform | None = None,
    ) -> None:
        super().__init__()
        if int(dim) != 13:
            raise ValueError("fixed-rescue theta must remain 13-dimensional")
        if int(d_ctx) < 2:
            raise ValueError("known-p0 context needs at least two dimensions")
        self.embedding = KnownP0Embedding(
            events, subset=subset, base_d_ctx=int(d_ctx) - 1)
        self.flow = NSF(
            dim=dim, ctx_dim=d_ctx, n_layers=n_layers,
            n_bins=n_bins, hidden=hidden, transform=transform)
        self.subset = subset
        self.hparams = {
            "d_ctx": int(d_ctx), "n_layers": int(n_layers),
            "n_bins": int(n_bins), "hidden": int(hidden), "dim": int(dim),
        }

    def log_prob(
            self, theta: torch.Tensor, polygon_x: torch.Tensor,
            event_x: torch.Tensor, observed_event: torch.Tensor, p0,
    ) -> torch.Tensor:
        context = self.embedding(
            polygon_x, event_x, observed_event, p0)
        return self.flow.log_prob(theta, context)

    @torch.no_grad()
    def sample_with_generator(
            self, n: int, polygon_x: torch.Tensor, event_x: torch.Tensor,
            observed_event: torch.Tensor, p0,
            generator: torch.Generator, *, batch_size: int = 2000,
    ) -> torch.Tensor:
        if len(polygon_x) != 1 or len(event_x) != 1:
            raise ValueError("sampler accepts exactly one conditioning context")
        if int(n) < 1 or int(batch_size) < 1:
            raise ValueError("posterior sample counts must be positive")
        context = self.embedding(
            polygon_x, event_x, observed_event, p0)[0]
        output = []
        for start in range(0, int(n), int(batch_size)):
            count = min(int(batch_size), int(n) - start)
            base = torch.randn(
                count, self.flow.dim, generator=generator,
                dtype=context.dtype, device="cpu").to(context.device)
            output.append(self.flow.push_base(base, context).cpu())
        return torch.cat(output, dim=0)


@dataclass(frozen=True)
class ExpandedGridBank:
    theta: torch.Tensor
    polygon: torch.Tensor
    total: torch.Tensor
    p0: torch.Tensor
    base_row: torch.Tensor
    grid_index: torch.Tensor
    injected: torch.Tensor
    audit: dict


def expand_log_bank_grid(
        theta: torch.Tensor, polygon_log: torch.Tensor,
        total_log: torch.Tensor, design: RescueDesign, *,
        occurrence_seed: int, allocation_seed: int,
) -> ExpandedGridBank:
    """Expand base rows over the frozen p0 grid using common random numbers.

    Candidate-major ordering is fixed: all base rows at p0=0, then all rows at
    .05, .10, and .20.  Resetting the private streams at every candidate makes
    the intervention nested under common occurrence/allocation randomness.
    """

    validate_p0_grid(P0_GRID)
    if theta.ndim != 2 or theta.shape[1] != 13:
        raise ValueError("Student bank theta must have shape (B,13)")
    if polygon_log.ndim != 2 or total_log.ndim != 2:
        raise ValueError("Student bank observations must be matrices")
    if len(theta) != len(polygon_log) or len(theta) != len(total_log):
        raise ValueError("Student bank row axes differ")
    if total_log.shape[1] != design.n_events \
            or polygon_log.shape[1] != design.n_polygons:
        raise ValueError("Student bank axes do not match rescue design")
    if not bool(torch.isfinite(theta).all()) \
            or not bool(torch.isfinite(total_log).all()) \
            or not bool(torch.isfinite(polygon_log).all()):
        raise ValueError("Student bank contains non-finite values")

    # Invert once.  Large untouched counts need not be recoverable exactly:
    # these temporary values are used only to identify base zeros.  Every
    # untouched stored log is copied from the source below.
    base_total_count = counts_from_log(total_log)
    base_polygon_count = counts_from_log(polygon_log)
    polygon_values, total_values, injections = [], [], []
    for p0 in P0_GRID:
        if p0 == 0.0:
            total_aug, polygon_aug = total_log.clone(), polygon_log.clone()
            changed_total = torch.zeros_like(total_log, dtype=torch.bool)
            changed_polygon = torch.zeros_like(polygon_log, dtype=torch.bool)
            injected = changed_total
        else:
            result = apply_rescue_counts(
                base_total_count, base_polygon_count, p0, design,
                occurrence_generator=torch.Generator(
                    device="cpu").manual_seed(int(occurrence_seed)),
                allocation_generator=torch.Generator(
                    device="cpu").manual_seed(int(allocation_seed)))
            changed_total = result.injected
            changed_polygon = result.polygon_increment > 0
            injected = result.injected
            total_aug, polygon_aug = total_log.clone(), polygon_log.clone()
            total_aug[changed_total] = torch.log(
                result.total[changed_total].to(total_log.dtype) + LOG_OFFSET)
            polygon_aug[changed_polygon] = torch.log(
                result.polygons[changed_polygon].to(polygon_log.dtype)
                + LOG_OFFSET)
        # The exact null and every untouched value must preserve storage bits.
        if not torch.equal(total_aug[~changed_total], total_log[~changed_total]):
            raise AssertionError("rescue changed an untouched total log float")
        if not torch.equal(
                polygon_aug[~changed_polygon], polygon_log[~changed_polygon]):
            raise AssertionError("rescue changed an untouched polygon log float")
        if p0 == 0.0 and (not torch.equal(total_aug, total_log)
                          or not torch.equal(polygon_aug, polygon_log)):
            raise AssertionError("p0=0 is not a bit-exact Student-bank null")
        total_values.append(total_aug)
        polygon_values.append(polygon_aug)
        injections.append(injected)

    injected = torch.stack(injections)
    if bool((injected[:-1] & ~injected[1:]).any()):
        raise AssertionError("common-random-number p0 ladder is not nested")
    n_base = len(theta)
    n_grid = len(P0_GRID)
    base_row = torch.arange(n_base, dtype=torch.long).repeat(n_grid)
    grid_index = torch.arange(n_grid, dtype=torch.long).repeat_interleave(n_base)
    p0 = torch.tensor(P0_GRID, dtype=total_log.dtype).repeat_interleave(n_base)
    return ExpandedGridBank(
        theta=theta.repeat((n_grid, 1)),
        polygon=torch.cat(polygon_values), total=torch.cat(total_values),
        p0=p0, base_row=base_row, grid_index=grid_index,
        injected=injected.reshape(n_grid * n_base, design.n_events),
        audit={
            "ordering": "candidate-major then base-row",
            "grid": list(P0_GRID), "base_rows": n_base,
            "expanded_rows": n_base * n_grid,
            "theta_sha256": sha256_array(theta.numpy()),
            "base_row_sha256": sha256_array(base_row.numpy()),
            "grid_index_sha256": sha256_array(grid_index.numpy()),
            "p0_sha256": sha256_array(p0.numpy()),
            "injected_per_grid": injected.sum((1, 2)).tolist(),
            "injected_sha256": sha256_array(injected.numpy()),
            "p0_zero_total_bit_exact": torch.equal(total_values[0], total_log),
            "p0_zero_polygon_bit_exact": torch.equal(
                polygon_values[0], polygon_log),
            "untouched_storage_bit_exact": True,
            "common_random_numbers_nested": True,
            "occurrence_seed": int(occurrence_seed),
            "allocation_seed": int(allocation_seed),
        },
    )


def expanded_split_indices(
        n_base: int, training_base: np.ndarray,
        validation_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Expand a disjoint base-row split only after it has been frozen."""

    training = np.asarray(training_base, dtype=np.int64).reshape(-1)
    validation = np.asarray(validation_base, dtype=np.int64).reshape(-1)
    if np.intersect1d(training, validation).size \
            or not np.array_equal(
                np.union1d(training, validation), np.arange(int(n_base))):
        raise ValueError("base split must be a disjoint complete partition")
    offsets = np.arange(len(P0_GRID), dtype=np.int64)[:, None] * int(n_base)
    expanded_training = np.sort((offsets + training[None, :]).reshape(-1))
    expanded_validation = np.sort((offsets + validation[None, :]).reshape(-1))
    if np.intersect1d(expanded_training, expanded_validation).size \
            or len(np.union1d(expanded_training, expanded_validation)) \
            != int(n_base) * len(P0_GRID):
        raise AssertionError("expanded split overlaps or does not cover grid bank")
    audit = {
        "split_frozen_on_base_rows_before_grid_expansion": True,
        "base_training_rows": int(len(training)),
        "base_validation_rows": int(len(validation)),
        "expanded_training_rows": int(len(expanded_training)),
        "expanded_validation_rows": int(len(expanded_validation)),
        "base_training_sha256": sha256_array(training),
        "base_validation_sha256": sha256_array(validation),
        "expanded_training_sha256": sha256_array(expanded_training),
        "expanded_validation_sha256": sha256_array(expanded_validation),
        "all_replicas_of_each_base_row_share_partition": True,
    }
    return expanded_training, expanded_validation, audit


def slice_rescue_design(design: RescueDesign, event: int) -> RescueDesign:
    """Extract one event without changing its train-design normalizer/score."""

    event = int(event)
    if not 0 <= event < design.n_events:
        raise IndexError("rescue-design event is out of range")
    lo = int(design.polygon_offsets[event])
    hi = int(design.polygon_offsets[event + 1])
    return RescueDesign(
        subset=design.subset,
        event_names=(design.event_names[event],),
        event_scores=design.event_scores[event:event + 1].clone(),
        raw_opportunity=design.raw_opportunity[event:event + 1].clone(),
        cell_probabilities=(design.cell_probabilities[event].clone(),),
        polygon_membership=(design.polygon_membership[event].clone(),),
        polygon_offsets=torch.tensor([0, hi - lo], dtype=torch.long),
        nonempty_polygon=design.nonempty_polygon[lo:hi].clone(),
        polygon_event_index=torch.zeros(hi - lo, dtype=torch.long),
        score_bin=design.score_bin[event:event + 1].clone(),
        train_log_opportunity_median=design.train_log_opportunity_median,
    )


def rescue_raw_counts(
        total_count, polygon_count, p0: float, design: RescueDesign, *,
        occurrence_seed: int, allocation_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Validate int64 simulator output and apply exact count-scale rescue."""

    if float(p0) not in P0_GRID:
        raise ValueError(f"p0 must be one of the frozen grid values {P0_GRID}")

    total = torch.as_tensor(total_count, device="cpu")
    polygon = torch.as_tensor(polygon_count, device="cpu")
    if total.ndim == 1:
        total = total[:, None]
    if total.ndim != 2 or polygon.ndim != 2:
        raise ValueError("raw forecast total/polygon arrays must be matrices")
    for label, value in (("total", total), ("polygon", polygon)):
        if not bool(torch.isfinite(value).all()) \
                or bool((value < 0).any()) \
                or not torch.equal(value, value.round()):
            raise ValueError(f"{label} simulator output is not a nonnegative count")
    total = total.to(torch.int64)
    polygon = polygon.to(torch.int64)
    if total.shape[1] != design.n_events \
            or polygon.shape[1] != design.n_polygons:
        raise ValueError("raw forecast axes do not match rescue design")
    probability = rescue_probability(
        torch.full((len(total),), float(p0), dtype=torch.float64),
        design.event_scores)
    occurrence = torch.Generator(device="cpu").manual_seed(
        int(occurrence_seed))
    allocation = torch.Generator(device="cpu").manual_seed(
        int(allocation_seed))
    # Preserve the exact-null no-consumption contract of Phase18.
    if float(p0) == 0.0:
        injected = torch.zeros_like(total, dtype=torch.bool)
        total_aug, polygon_aug = total.clone(), polygon.clone()
        changed_polygon = 0
    else:
        uniform = torch.rand(
            total.shape, dtype=torch.float64, generator=occurrence)
        injected = (total == 0) & (uniform < probability)
        total_aug, polygon_aug = total.clone(), polygon.clone()
        total_aug.add_(injected.to(torch.int64))
        changed_polygon = 0
        for event in range(design.n_events):
            # Draw every potential cell so resetting allocation_seed across the
            # grid gives identical allocations on shared injected rows.
            cell = torch.multinomial(
                design.cell_probabilities[event].to(torch.float64), len(total),
                replacement=True, generator=allocation)
            lo, hi = (int(design.polygon_offsets[event]),
                      int(design.polygon_offsets[event + 1]))
            if hi == lo:
                continue
            membership = design.polygon_membership[event][:, cell].T.to(
                torch.int64)
            delta = membership * injected[:, event:event + 1].to(torch.int64)
            polygon_aug[:, lo:hi].add_(delta)
            changed_polygon += int((delta > 0).sum())
    return total_aug.numpy(), polygon_aug.numpy(), {
        "injected_event_cells": int(injected.sum()),
        "changed_polygon_cells": int(changed_polygon),
        "raw_counts_int64_before_addition": True,
        "event_increment_bounded_zero_one": bool(torch.all(
            (total_aug - total == 0) | (total_aug - total == 1))),
    }


def _same_p0_context_derangements(
        local_indices: torch.Tensor, p0: torch.Tensor,
        mask: torch.Tensor, generator: torch.Generator,
) -> tuple[torch.Tensor, dict]:
    """Derange validation contexts within each p0 and full/LOO regime."""

    mapping = local_indices.clone()
    rows_meta = {}
    p0_cpu = p0.detach().cpu()
    for grid_index, level in enumerate(P0_GRID):
        same_grid = torch.isclose(
            p0_cpu, torch.tensor(level, dtype=p0_cpu.dtype),
            atol=0.0, rtol=0.0)
        for regime, regime_mask in (
                ("full", mask.all(1)),
                ("loo", (~mask).sum(1) == 1)):
            rows = torch.nonzero(same_grid & regime_mask).flatten()
            if len(rows) < 2:
                raise RuntimeError(
                    f"context gate needs >=2 rows for p0={level}/{regime}")
            order = torch.randperm(len(rows), generator=generator)
            source_position = torch.empty_like(order)
            source_position[order] = order.roll(1)
            source = rows[source_position]
            if torch.any(source == rows):
                raise AssertionError("context derangement has a fixed point")
            mapping[rows] = source
            rows_meta[f"p0_{grid_index}_{regime}"] = {
                "p0": float(level), "regime": regime,
                "rows": int(len(rows)),
                "target_local_sha256": sha256_array(rows.numpy()),
                "source_local_sha256": sha256_array(source.numpy()),
            }
    return mapping, rows_meta


def train_known_p0_npe(
        model: KnownP0EventMaskNPE, theta: torch.Tensor,
        polygon_x: torch.Tensor, event_x: torch.Tensor, p0: torch.Tensor,
        training_index: np.ndarray, validation_index: np.ndarray, *,
        device: str | torch.device, schedule_seed: int,
        minibatch_seed: int, validation_mask_seed: int,
        context_permutation_seed: int, batch_size: int = 512,
        learning_rate: float = 5e-4, max_epochs: int = 300,
        patience: int = 20, verbose: bool = True,
) -> tuple[dict, dict]:
    """Phase-16 training logic with p0-aware, within-grid context gates."""

    seeds = (schedule_seed, minibatch_seed, validation_mask_seed,
             context_permutation_seed)
    if len(set(map(int, seeds))) != 4:
        raise ValueError("training RNG streams must be distinct")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but unavailable")
    training = torch.as_tensor(training_index, dtype=torch.long)
    validation = torch.as_tensor(validation_index, dtype=torch.long)
    if len(torch.unique(torch.cat((training, validation)))) \
            != len(training) + len(validation):
        raise ValueError("simulation train/validation rows overlap")
    model.embedding.set_standardisation(
        polygon_x[training], event_x[training], p0[training])
    transformed, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(transformed[training])
    n_events = event_x.shape[1]
    validation_generator = torch.Generator().manual_seed(
        int(validation_mask_seed))
    validation_mask, validation_mask_audit = exact_half_mask_schedule(
        len(validation), n_events, validation_generator)

    model.to(dev)
    theta_d, polygon_d = theta.to(dev), polygon_x.to(dev)
    event_d, p0_d = event_x.to(dev), p0.to(dev)
    validation_d = validation.to(dev)
    validation_mask_d = validation_mask.to(dev)
    validation_local = torch.arange(len(validation), dtype=torch.long)

    def validation_nll(target_local, context_local) -> float:
        if target_local.shape != context_local.shape:
            raise ValueError("validation target/context shapes differ")
        loss_sum, count = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(target_local), 4096):
                target_pos = target_local[start:start + 4096].to(dev)
                context_pos = context_local[start:start + 4096].to(dev)
                target_rows = validation_d[target_pos]
                context_rows = validation_d[context_pos]
                # p0 is fixed to the target model and derangements are within
                # grid, so context and target values are equal by construction.
                loss = -model.log_prob(
                    theta_d[target_rows], polygon_d[context_rows],
                    event_d[context_rows], validation_mask_d[context_pos],
                    p0_d[target_rows])
                loss_sum += float(loss.sum().cpu())
                count += len(target_rows)
        return loss_sum / count

    model.eval()
    initial = validation_nll(validation_local, validation_local)
    schedule_generator = torch.Generator().manual_seed(int(schedule_seed))
    minibatch_generator = torch.Generator().manual_seed(int(minibatch_seed))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=8)
    best, best_state, bad = initial, copy.deepcopy(model.state_dict()), 0
    history = {"train": [], "validation": [],
               "initial_validation": float(initial)}
    mask_hashes = []
    for epoch in range(int(max_epochs)):
        model.train()
        epoch_mask, audit = exact_half_mask_schedule(
            len(training), n_events, schedule_generator)
        mask_hashes.append(audit["mask_sha256"])
        order = torch.randperm(len(training), generator=minibatch_generator)
        total_loss, seen = 0.0, 0
        for start in range(0, len(order), int(batch_size)):
            local = order[start:start + int(batch_size)]
            rows = training[local].to(dev)
            loss = -model.log_prob(
                theta_d[rows], polygon_d[rows], event_d[rows],
                epoch_mask[local].to(dev), p0_d[rows]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite Phase24 loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(rows)
            seen += len(rows)
        model.eval()
        validation_loss = validation_nll(validation_local, validation_local)
        scheduler.step(validation_loss)
        history["train"].append(total_loss / seen)
        history["validation"].append(validation_loss)
        if validation_loss < best - MIN_VALIDATION_IMPROVEMENT:
            best, best_state, bad = validation_loss, copy.deepcopy(
                model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or bad >= int(patience)):
            print(f"epoch {epoch:3d} Phase24 train {total_loss/seen:.4f} "
                  f"val {validation_loss:.4f} best {best:.4f} bad {bad}",
                  flush=True)
        if bad >= int(patience):
            break
    model.load_state_dict(best_state)

    permutation_generator = torch.Generator().manual_seed(
        int(context_permutation_seed))
    mapping, group_meta = _same_p0_context_derangements(
        validation_local, p0[validation], validation_mask,
        permutation_generator)
    context_rows, failures = {}, []
    for key, meta in group_meta.items():
        level = torch.tensor(meta["p0"], dtype=p0.dtype)
        target = torch.nonzero(
            torch.isclose(p0[validation].cpu(), level, atol=0.0, rtol=0.0)
            & (validation_mask.all(1) if meta["regime"] == "full"
               else ((~validation_mask).sum(1) == 1))).flatten()
        correct = validation_nll(target, target)
        mismatched = validation_nll(target, mapping[target])
        margin = mismatched - correct
        passed = bool(math.isfinite(margin)
                      and margin >= MIN_CONTEXT_NLL_MARGIN)
        if not passed:
            failures.append(
                f"{key}: mismatched-minus-correct NLL {margin:.6g} below "
                f"{MIN_CONTEXT_NLL_MARGIN}")
        context_rows[key] = {
            **meta, "correct_context_nll": float(correct),
            "mismatched_context_nll": float(mismatched),
            "mismatched_minus_correct_nll": float(margin), "passed": passed,
        }
    model.cpu().eval()
    history.update({
        "best_validation": float(best),
        "epochs_run": len(history["train"]),
        "validation_improvement": float(initial - best),
        "validation_learning_gate": {
            "passed": bool(best < initial - MIN_VALIDATION_IMPROVEMENT),
            "minimum_improvement": MIN_VALIDATION_IMPROVEMENT,
            "initial_nll": float(initial), "best_nll": float(best),
        },
    })
    audit = {
        "validation_mask": validation_mask_audit,
        "epoch_mask_hashes": mask_hashes,
        "context_distribution": {
            "full_fraction": 0.5, "loo_fraction": 0.5,
            "known_p0_grid": list(P0_GRID)},
        "standardisation": (
            "outcome moments and theta moments use simulation-training base "
            "rows only; p0 uses frozen grid moments"),
        "validation_context_dependence": {
            "passed": not failures,
            "minimum_mismatched_minus_correct_nll": MIN_CONTEXT_NLL_MARGIN,
            "permutation_within_same_p0_and_mask_regime": True,
            "mapping_sha256": sha256_array(mapping.numpy()),
            "hard_failures": failures, "groups": context_rows,
        },
    }
    return history, audit


@torch.no_grad()
def simulation_sbc_known_p0(
        model: KnownP0EventMaskNPE, prior, simulator,
        design: RescueDesign, *, p0: float, regime: str,
        n_sbc: int, n_posterior: int, theta_seed: int,
        simulator_seed: int, occurrence_seed: int, allocation_seed: int,
        mask_seed: int, posterior_seed: int, device: str | torch.device,
) -> dict:
    """Simulation SBC for theta conditional on one known p0 grid value."""

    if float(p0) not in P0_GRID:
        raise ValueError("SBC p0 is outside the frozen grid")
    if regime not in {"full", "loo"}:
        raise ValueError("SBC regime must be full or loo")
    seeds = (theta_seed, simulator_seed, occurrence_seed, allocation_seed,
             mask_seed, posterior_seed)
    if len(set(map(int, seeds))) != len(seeds):
        raise ValueError("SBC RNG streams must be distinct")
    if int(n_sbc) < 20 or int(n_posterior) < 50:
        raise ValueError("SBC requires >=20 observations and >=50 draws")
    torch.manual_seed(int(theta_seed))
    theta = prior.sample(int(n_sbc)).cpu()
    base = simulator.simulate(
        theta, subset="Train", seed=int(simulator_seed), log_scale=True)
    total, polygon, _ = augment_log_counts(
        base["total"], base["poly"], float(p0), design,
        occurrence_seed=int(occurrence_seed),
        allocation_seed=int(allocation_seed))
    n_events = total.shape[1]
    mask = torch.ones(int(n_sbc), n_events, dtype=torch.bool)
    masked_event = np.full(int(n_sbc), -1, dtype=np.int64)
    if regime == "loo":
        generator = torch.Generator().manual_seed(int(mask_seed))
        selected = torch.randint(
            n_events, (int(n_sbc),), generator=generator)
        mask[torch.arange(int(n_sbc)), selected] = False
        masked_event = selected.numpy()
    posterior_generator = torch.Generator().manual_seed(int(posterior_seed))
    model = model.to(device).eval()
    ranks = np.empty((int(n_sbc), 13), dtype=np.float64)
    posterior_sd = np.empty_like(ranks)
    for row in range(int(n_sbc)):
        draws = model.sample_with_generator(
            int(n_posterior), polygon[row:row + 1].to(device),
            total[row:row + 1].to(device), mask[row:row + 1].to(device),
            float(p0), posterior_generator)
        ranks[row] = (draws < theta[row]).double().mean(0).numpy()
        posterior_sd[row] = draws.double().std(0, unbiased=False).numpy()
    model.cpu().eval()
    prior_sd = theta.double().std(0, unbiased=False).numpy()
    return {
        "p0": float(p0), "regime": regime,
        "n_sbc": int(n_sbc), "n_posterior": int(n_posterior),
        "seeds": {
            "theta": int(theta_seed), "simulator": int(simulator_seed),
            "occurrence": int(occurrence_seed),
            "allocation": int(allocation_seed), "mask": int(mask_seed),
            "posterior": int(posterior_seed)},
        "masked_event_sha256": sha256_array(masked_event),
        "mask_sha256": sha256_array(mask.numpy()),
        "rank_sha256": sha256_array(ranks),
        "gate": _rank_gate(ranks, posterior_sd, prior_sd),
    }


def save_known_p0_model(
        model: KnownP0EventMaskNPE, path: Path | str, metadata: dict,
) -> Path:
    transform = model.flow.transform
    bounds = {int(index): (float(transform.lo[index]),
                           float(transform.hi[index]))
              for index in torch.where(transform.is_unif)[0]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "kind": "phase24_known_p0_eventmask_student_npe",
        "schema_version": SCHEMA_VERSION,
        "state": model.state_dict(), "subset": model.subset,
        "hparams": model.hparams, "bounds": bounds,
        "p0_grid": list(P0_GRID), "metadata": metadata,
    }, temporary)
    os.replace(temporary, path)
    return path


def load_known_p0_model(
        events: Sequence, path: Path | str,
) -> KnownP0EventMaskNPE:
    checkpoint = torch.load(
        Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("kind") != "phase24_known_p0_eventmask_student_npe" \
            or checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("checkpoint is not a Phase24 known-p0 event-mask NPE")
    validate_p0_grid(checkpoint.get("p0_grid"))
    transform = ParamTransform(
        checkpoint["hparams"]["dim"], checkpoint["bounds"])
    model = KnownP0EventMaskNPE(
        events, subset=checkpoint["subset"], transform=transform,
        **checkpoint["hparams"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()


class AllCandidateLOOFirewall(EventLOOFirewall):
    """Release a label only after one artifact contains every p0 candidate."""

    def accept_all_candidates(
            self, path: Path | str, *, expected_event_id: int,
            expected_checkpoint_sha256: str, draws: int,
            polygon_count: int, expected_source_bundle_sha256: str,
    ) -> dict:
        path = Path(path)
        if not path.is_file() or path.suffix != ".npz":
            raise RuntimeError("held-out label remains locked: forecast is absent")
        with np.load(path, allow_pickle=False) as artifact:
            required = {
                "p0_grid", "candidate_complete", "total_predictive_count",
                "polygon_predictive_count", "stage2_source_bundle_sha256",
                "forecast_complete", "checkpoint_sha256",
            }
            if not required.issubset(artifact.files):
                raise RuntimeError(
                    "held-out label remains locked: all-candidate fields absent")
            grid = artifact["p0_grid"]
            complete = artifact["candidate_complete"]
            total = artifact["total_predictive_count"]
            polygon = artifact["polygon_predictive_count"]
            source = str(artifact["stage2_source_bundle_sha256"].item())
            if not np.array_equal(grid, P0_GRID_ARRAY) \
                    or complete.shape != (len(P0_GRID),) \
                    or not np.issubdtype(complete.dtype, np.bool_) \
                    or not bool(complete.all()) \
                    or total.shape != (len(P0_GRID), int(draws)) \
                    or polygon.shape != (
                        len(P0_GRID), int(draws), int(polygon_count)) \
                    or not np.issubdtype(total.dtype, np.integer) \
                    or not np.issubdtype(polygon.dtype, np.integer) \
                    or np.any(total < 0) or np.any(polygon < 0) \
                    or source != expected_source_bundle_sha256 \
                    or not bool(artifact["forecast_complete"].item()):
                raise RuntimeError(
                    "held-out label remains locked: candidate grid is incomplete")
        persisted = super().accept_persisted_forecast(
            path, expected_event_id=int(expected_event_id),
            expected_checkpoint_sha256=expected_checkpoint_sha256)
        return {**persisted, "all_candidates_persisted": True,
                "p0_grid": list(P0_GRID)}


def _score_delta(candidate: dict, reference: dict, block: str, key: str) -> float:
    return float(candidate[block][key] - reference[block][key])


def fixed_grid_max_t_gate(
        event_rows: Sequence[dict], *, bootstrap_seed: int,
        bootstrap_replicates: int,
) -> dict:
    """Selection-adjusted paired event gate for nonzero p0 versus identity.

    Each row contains ``scores`` in frozen grid order and may additionally
    contain ``established_reference``.  Simultaneous one-sided 90% upper bounds
    use a centered, studentized paired event bootstrap and one maximum over
    every candidate, reference family, and total/polygon compound block.
    """

    n_events = len(event_rows)
    if n_events < 10 or int(bootstrap_replicates) < 1000:
        raise ValueError("fixed-grid gate needs >=10 events and >=1000 bootstraps")
    comparisons = []
    for candidate_index in range(1, len(P0_GRID)):
        for reference_name in ("internal_p0_zero", "established_reference"):
            for block in ("total_component", "mean_polygon_component"):
                values = []
                for row in event_rows:
                    scores = row.get("scores")
                    if not isinstance(scores, list) or len(scores) != len(P0_GRID):
                        raise ValueError("event row lacks a complete frozen score grid")
                    reference = (scores[0] if reference_name == "internal_p0_zero"
                                 else row.get("established_reference"))
                    if reference is None:
                        raise ValueError("established Phase16 reference is required")
                    values.append(_score_delta(
                        scores[candidate_index], reference, block, "compound"))
                comparisons.append({
                    "candidate_index": candidate_index,
                    "p0": P0_GRID[candidate_index],
                    "reference": reference_name, "block": block,
                    "delta": np.asarray(values, dtype=np.float64),
                })
    matrix = np.stack([row["delta"] for row in comparisons])
    if not np.isfinite(matrix).all():
        raise ValueError("fixed-grid score deltas are non-finite")
    means = matrix.mean(1)
    standard_errors = matrix.std(1, ddof=1) / math.sqrt(n_events)
    generator = np.random.default_rng(int(bootstrap_seed))
    indices = generator.integers(
        0, n_events, size=(int(bootstrap_replicates), n_events))
    bootstrap_means = matrix[:, indices].mean(2)
    standardized = np.zeros_like(bootstrap_means)
    positive_se = standard_errors > 0
    standardized[positive_se] = (
        bootstrap_means[positive_se] - means[positive_se, None]) \
        / standard_errors[positive_se, None]
    maximum_t = standardized.max(0)
    critical = float(np.quantile(maximum_t, 0.90))
    upper = means + critical * standard_errors
    lookup = {}
    comparison_rows = []
    for index, row in enumerate(comparisons):
        key = (row["candidate_index"], row["reference"], row["block"])
        lookup[key] = float(upper[index])
        comparison_rows.append({
            "candidate_index": row["candidate_index"], "p0": row["p0"],
            "reference": row["reference"], "block": row["block"],
            "mean_delta": float(means[index]),
            "standard_error": float(standard_errors[index]),
            "simultaneous_one_sided_90_upper": float(upper[index]),
        })

    candidate_rows = []
    for candidate_index in range(1, len(P0_GRID)):
        references = {}
        all_reference_conditions = []
        for reference_name in ("internal_p0_zero", "established_reference"):
            component_deltas = {}
            for block in ("total_component", "mean_polygon_component"):
                component_deltas[block] = {}
                for metric in (
                        "compound", "crps", "twcrps_at_100",
                        "brier_y_equals_zero"):
                    values = []
                    for event in event_rows:
                        reference = (
                            event["scores"][0]
                            if reference_name == "internal_p0_zero"
                            else event["established_reference"])
                        values.append(_score_delta(
                            event["scores"][candidate_index], reference,
                            block, metric))
                    component_deltas[block][metric] = float(np.mean(values))
            conditions = {
                "total_compound_simultaneous_upper_below_zero": (
                    lookup[(candidate_index, reference_name,
                            "total_component")] < 0),
                "polygon_compound_simultaneous_upper_below_zero": (
                    lookup[(candidate_index, reference_name,
                            "mean_polygon_component")] < 0),
                "point_total_crps_non_worse": (
                    component_deltas["total_component"]["crps"] <= 0),
                "point_polygon_crps_non_worse": (
                    component_deltas["mean_polygon_component"]["crps"] <= 0),
                "point_total_twcrps_non_worse": (
                    component_deltas["total_component"]["twcrps_at_100"] <= 0),
                "point_polygon_twcrps_non_worse": (
                    component_deltas["mean_polygon_component"][
                        "twcrps_at_100"] <= 0),
                "point_total_zero_brier_strictly_lower": (
                    component_deltas["total_component"][
                        "brier_y_equals_zero"] < 0),
                "point_polygon_zero_brier_strictly_lower": (
                    component_deltas["mean_polygon_component"][
                        "brier_y_equals_zero"] < 0),
            }
            references[reference_name] = {
                "component_mean_deltas": component_deltas,
                "conditions": conditions, "passed": bool(all(conditions.values())),
            }
            all_reference_conditions.append(all(conditions.values()))
        candidate_rows.append({
            "candidate_index": candidate_index, "p0": P0_GRID[candidate_index],
            "references": references,
            "passed": bool(all(all_reference_conditions)),
        })
    passing = [row for row in candidate_rows if row["passed"]]
    selected = passing[0] if passing else None
    return {
        "p0_grid": list(P0_GRID),
        "selected_p0": 0.0 if selected is None else selected["p0"],
        "selected_candidate_index": 0 if selected is None else selected[
            "candidate_index"],
        "positive_rescue_selected": selected is not None,
        "identity_fallback": selected is None,
        "selection_rule": (
            "smallest positive p0 passing every condition versus both the "
            "same-model p0=0 control and frozen Phase16 identity reference; "
            "otherwise p0=0 identity fallback"),
        "candidate_results": candidate_rows,
        "simultaneous_bootstrap": {
            "method": "centered studentized paired-event max-T",
            "confidence": 0.90, "seed": int(bootstrap_seed),
            "replicates": int(bootstrap_replicates),
            "resampling_unit": "whole train event",
            "paired_across_candidates_references_and_blocks": True,
            "critical_max_t": critical,
            "bootstrap_index_sha256": sha256_array(indices),
            "comparisons": comparison_rows,
        },
    }
