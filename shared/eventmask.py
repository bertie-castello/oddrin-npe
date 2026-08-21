"""Mask-aware Student-t NPE for honest leave-one-event-out prediction.

This is an isolated Phase-16 implementation.  A boolean mask is part of every
conditioning context.  When event ``e`` is masked, both its event-total token
and every polygon token belonging to it are excluded from their respective
pooling operations; filling the masked outcome columns with arbitrary finite
values therefore cannot change the posterior.

The production training distribution is fixed at 50% fully observed contexts
and 50% contexts with exactly one uniformly selected train event masked.  It is
trained only on prior-predictive simulations.  Real outcomes are not accepted
by this module's training API.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from .config import CACHE_DIR, PARAM_NAMES, UNIFORM_BOUNDS
from .flows import NSF, ParamTransform
from .robust_sim import NU_MAX, NU_MIN
from .summaries import all_event_features, all_polygon_features


T_PARAM_NAMES = tuple(PARAM_NAMES) + ("nu",)
MASK_SCHEMA_VERSION = 1
MASK_FULL_FRACTION = 0.5
MASK_LOO_FRACTION = 0.5
MIN_VALIDATION_IMPROVEMENT = 1e-4
MIN_CONTEXT_NLL_MARGIN = 1e-2


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(value.dtype.str.encode("ascii"))
    h.update(json.dumps(value.shape).encode("ascii"))
    h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def student_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}


def mlp(d_in: int, d_out: int, hidden: int, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = d_in
    for _ in range(depth):
        layers.extend((nn.Linear(current, hidden), nn.ReLU()))
        current = hidden
    layers.append(nn.Linear(current, d_out))
    return nn.Sequential(*layers)


class EventMaskEmbedding(nn.Module):
    """Hierarchical embedding whose pooling is explicitly event-mask aware."""

    def __init__(
            self, events: Sequence, subset: str = "Train", d_poly: int = 48,
            d_event: int = 64, d_out: int = 128, hidden: int = 96,
    ) -> None:
        super().__init__()
        kept_events = [event for event in events
                       if subset == "All" or event.flag == subset]
        if not kept_events:
            raise ValueError("event-mask embedding requires at least one event")
        self.subset = subset
        self.n_events = len(kept_events)

        polygon_features = all_polygon_features(events, subset)
        event_features = all_event_features(events, subset)
        polygon_event, keep_polygon = [], []
        for local_event, event in enumerate(kept_events):
            polygon_event.append(torch.full(
                (event.n_poly,), local_event, dtype=torch.long))
            keep_polygon.append(~event.poly_empty)
        polygon_event = torch.cat(polygon_event)
        keep_polygon = torch.cat(keep_polygon)
        kept_polygon_event = polygon_event[keep_polygon]
        counts = torch.bincount(
            kept_polygon_event, minlength=self.n_events).float()
        if torch.any(counts <= 0):
            raise ValueError("every retained event needs a non-empty polygon")

        self.register_buffer("keep_polygon", keep_polygon)
        self.register_buffer("polygon_event", kept_polygon_event)
        self.register_buffer("polygon_count", counts)
        self.register_buffer("polygon_features", polygon_features[keep_polygon])
        self.register_buffer("event_features", event_features)
        self.register_buffer(
            "polygon_x_mean", torch.zeros(int(keep_polygon.sum())))
        self.register_buffer(
            "polygon_x_std", torch.ones(int(keep_polygon.sum())))
        self.register_buffer("event_x_mean", torch.zeros(self.n_events))
        self.register_buffer("event_x_std", torch.ones(self.n_events))
        self.register_buffer(
            "polygon_feature_mean", polygon_features[keep_polygon].mean(0))
        self.register_buffer(
            "polygon_feature_std",
            polygon_features[keep_polygon].std(0).clamp_min(1e-6))
        self.register_buffer("event_feature_mean", event_features.mean(0))
        self.register_buffer(
            "event_feature_std", event_features.std(0).clamp_min(1e-6))

        self.polygon_net = mlp(
            1 + polygon_features.shape[1], d_poly, hidden)
        # The explicit observed-mask channel makes mask provenance part of the
        # learned context even though masked event tokens are removed later.
        self.event_net = mlp(
            2 * d_poly + 1 + event_features.shape[1] + 1,
            d_event, hidden)
        self.output_net = mlp(2 * d_event, d_out, hidden)
        self.d_out = d_out

    def set_standardisation(
            self, polygon_x: torch.Tensor, event_x: torch.Tensor,
    ) -> None:
        """Fit moments on simulation-training rows only, before masking."""

        if polygon_x.ndim != 2 or event_x.ndim != 2:
            raise ValueError("standardisation tensors must be matrices")
        polygon_kept = polygon_x[:, self.keep_polygon]
        self.polygon_x_mean.copy_(polygon_kept.mean(0))
        self.polygon_x_std.copy_(polygon_kept.std(0).clamp_min(1e-6))
        self.event_x_mean.copy_(event_x.mean(0))
        self.event_x_std.copy_(event_x.std(0).clamp_min(1e-6))

    def _validate_mask(
            self, observed_event: torch.Tensor, batch_size: int,
    ) -> torch.Tensor:
        mask = torch.as_tensor(
            observed_event, device=self.event_features.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask[None, :].expand(batch_size, -1)
        if mask.shape != (batch_size, self.n_events):
            raise ValueError(
                f"observed-event mask must have shape ({batch_size},{self.n_events})")
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("at least one event must remain observed in every context")
        return mask

    def event_tokens(
            self, polygon_x: torch.Tensor, event_x: torch.Tensor,
            observed_event: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if polygon_x.ndim != 2 or event_x.ndim != 2:
            raise ValueError("masked embedding inputs must be matrices")
        batch_size = len(event_x)
        mask = self._validate_mask(observed_event, batch_size)
        # Replace excluded values *before* arithmetic/token networks.  Masking
        # only after tokenization makes NaN*0 poison scatter-add pooling and
        # can let extreme finite sentinels overflow a discarded token.
        event_clean = torch.where(
            mask, event_x, self.event_x_mean[None, :])
        event_standard = (
            (event_clean - self.event_x_mean) / self.event_x_std)
        polygon_kept = polygon_x[:, self.keep_polygon]
        polygon_observed = mask[:, self.polygon_event]
        polygon_clean = torch.where(
            polygon_observed, polygon_kept,
            self.polygon_x_mean[None, :])
        polygon_standard = (
            (polygon_clean - self.polygon_x_mean) / self.polygon_x_std)
        polygon_feature = (
            (self.polygon_features - self.polygon_feature_mean)
            / self.polygon_feature_std)
        polygon_token = self.polygon_net(torch.cat((
            polygon_standard.unsqueeze(-1),
            polygon_feature[None, :, :].expand(batch_size, -1, -1),
        ), dim=-1))

        # Exclude masked polygons before both the mean and max polygon pools.
        dimension = polygon_token.shape[-1]
        scatter_index = self.polygon_event[None, :, None].expand(
            batch_size, -1, dimension)
        mean_pool = torch.zeros(
            batch_size, self.n_events, dimension,
            device=polygon_token.device, dtype=polygon_token.dtype)
        mean_pool.scatter_add_(
            1, scatter_index,
            polygon_token * polygon_observed[:, :, None].to(polygon_token.dtype))
        denominator = (
            self.polygon_count[None, :, None]
            * mask[:, :, None].to(polygon_token.dtype)).clamp_min(1.0)
        mean_pool = mean_pool / denominator
        masked_polygon_token = torch.where(
            polygon_observed[:, :, None], polygon_token,
            torch.full_like(polygon_token, -torch.inf))
        max_pool = torch.full_like(mean_pool, -torch.inf)
        max_pool.scatter_reduce_(
            1, scatter_index, masked_polygon_token,
            reduce="amax", include_self=True)
        max_pool = torch.where(
            mask[:, :, None], max_pool, torch.zeros_like(max_pool))
        if not torch.isfinite(max_pool).all():
            raise RuntimeError("masked polygon max pool contains a non-finite value")

        event_feature = (
            (self.event_features - self.event_feature_mean)
            / self.event_feature_std)
        event_input = torch.cat((
            mean_pool, max_pool, event_standard.unsqueeze(-1),
            event_feature[None, :, :].expand(batch_size, -1, -1),
            mask[:, :, None].to(event_standard.dtype),
        ), dim=-1)
        event_token = self.event_net(event_input)
        # Exclude masked event tokens from the global mean and max pools.
        event_token = torch.where(
            mask[:, :, None], event_token, torch.zeros_like(event_token))
        return event_token, mask

    def forward(
            self, polygon_x: torch.Tensor, event_x: torch.Tensor,
            observed_event: torch.Tensor,
    ) -> torch.Tensor:
        token, mask = self.event_tokens(polygon_x, event_x, observed_event)
        count = mask.sum(dim=1, keepdim=True).to(token.dtype)
        mean_pool = token.sum(dim=1) / count
        masked_for_max = torch.where(
            mask[:, :, None], token, torch.full_like(token, -torch.inf))
        max_pool = masked_for_max.max(dim=1).values
        if not torch.isfinite(max_pool).all():
            raise RuntimeError("masked event max pool contains a non-finite value")
        return self.output_net(torch.cat((mean_pool, max_pool), dim=-1))


class EventMaskNPE(nn.Module):
    """Conditional NSF whose observation includes an explicit event mask."""

    def __init__(
            self, events: Sequence, subset: str = "Train", d_ctx: int = 128,
            n_layers: int = 8, n_bins: int = 8, hidden: int = 128,
            dim: int = 13, transform: ParamTransform | None = None,
    ) -> None:
        super().__init__()
        self.embedding = EventMaskEmbedding(
            events, subset=subset, d_out=d_ctx)
        self.flow = NSF(
            dim=dim, ctx_dim=d_ctx, n_layers=n_layers,
            n_bins=n_bins, hidden=hidden, transform=transform)
        self.subset = subset
        self.hparams = {
            "d_ctx": d_ctx, "n_layers": n_layers, "n_bins": n_bins,
            "hidden": hidden, "dim": dim,
        }

    def log_prob(
            self, theta: torch.Tensor, polygon_x: torch.Tensor,
            event_x: torch.Tensor, observed_event: torch.Tensor,
    ) -> torch.Tensor:
        context = self.embedding(polygon_x, event_x, observed_event)
        return self.flow.log_prob(theta, context)

    @torch.no_grad()
    def sample_with_generator(
            self, n: int, polygon_x: torch.Tensor, event_x: torch.Tensor,
            observed_event: torch.Tensor, generator: torch.Generator,
            *, batch_size: int = 2000,
    ) -> torch.Tensor:
        if len(polygon_x) != 1 or len(event_x) != 1:
            raise ValueError(
                "sample_with_generator accepts exactly one conditioning context")
        if int(n) < 1 or int(batch_size) < 1:
            raise ValueError("posterior sample counts must be positive")
        context = self.embedding(polygon_x, event_x, observed_event)[0]
        output = []
        for start in range(0, int(n), batch_size):
            count = min(batch_size, int(n) - start)
            base = torch.randn(
                count, self.flow.dim, generator=generator,
                dtype=context.dtype, device="cpu").to(context.device)
            output.append(self.flow.push_base(base, context).cpu())
        return torch.cat(output, dim=0)


def deterministic_split(
        n_rows: int, validation_fraction: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_rows < 2 or not 0 < validation_fraction < 1:
        raise ValueError("invalid simulation split request")
    order = np.random.default_rng(int(seed)).permutation(n_rows)
    n_validation = min(max(int(round(validation_fraction * n_rows)), 1),
                       n_rows - 1)
    validation = np.sort(order[:n_validation]).astype(np.int64)
    training = np.sort(order[n_validation:]).astype(np.int64)
    return training, validation


def exact_half_mask_schedule(
        n_rows: int, n_events: int, generator: torch.Generator,
) -> tuple[torch.Tensor, dict]:
    """Create exactly floor/ceil 50:50 full versus one-event-masked rows."""

    if n_rows < 2 or n_events < 2:
        raise ValueError("mask schedule requires >=2 rows and >=2 events")
    permutation = torch.randperm(n_rows, generator=generator)
    n_loo = n_rows // 2
    loo_rows = permutation[:n_loo]
    full_rows = permutation[n_loo:]
    mask = torch.ones(n_rows, n_events, dtype=torch.bool)
    masked_event = torch.full((n_rows,), -1, dtype=torch.long)
    selected_event = torch.randint(
        n_events, (n_loo,), generator=generator)
    mask[loo_rows, selected_event] = False
    masked_event[loo_rows] = selected_event
    audit = {
        "n_rows": int(n_rows), "n_events": int(n_events),
        "n_full": int(len(full_rows)), "n_loo": int(n_loo),
        "full_fraction": float(len(full_rows) / n_rows),
        "loo_fraction": float(n_loo / n_rows),
        "mask_sha256": sha256_array(mask.numpy()),
        "masked_event_sha256": sha256_array(masked_event.numpy()),
        "masked_event_counts": torch.bincount(
            selected_event, minlength=n_events).tolist(),
        "exactly_one_masked_on_loo_rows": True,
    }
    return mask, audit


def design_only_event_folds(
        events: Sequence, *, n_folds: int = 5, seed: int = 20260815,
) -> tuple[np.ndarray, dict]:
    """Frozen balanced folds using only exposure, polygon count, and event ID."""

    train = [event for event in events if event.flag == "Train"]
    if len(train) < n_folds:
        raise ValueError("fewer train events than requested design folds")
    exposure, polygon_count, identifiers = [], [], []
    for event in train:
        cell_mmi = torch.nan_to_num(event.haz_mmi, nan=-1e9).max(dim=1).values
        exposed = float(event.pop[cell_mmi >= 6.0].sum())
        exposure.append(math.log(exposed + 10.0))
        polygon_count.append(int((~event.poly_empty).sum()))
        identifiers.append(int(event.event_id))
    exposure_array = np.asarray(exposure)
    count_array = np.asarray(polygon_count)
    exposure_edges = np.quantile(exposure_array, (0.25, 0.5, 0.75))
    count_edges = np.quantile(count_array, (0.25, 0.5, 0.75))
    strata = (
        np.searchsorted(exposure_edges, exposure_array, side="right") * 4
        + np.searchsorted(count_edges, count_array, side="right"))
    folds = np.full(len(train), -1, dtype=np.int64)
    fold_size = np.zeros(n_folds, dtype=np.int64)
    for stratum in sorted(np.unique(strata)):
        rows = np.flatnonzero(strata == stratum)
        rows = sorted(rows, key=lambda row: hashlib.sha256(
            f"{seed}:{identifiers[row]}".encode("ascii")).hexdigest())
        for row in rows:
            minimum = fold_size.min()
            candidates = np.flatnonzero(fold_size == minimum)
            tie = int(hashlib.sha256(
                f"{seed}:{stratum}:{identifiers[row]}:fold".encode("ascii")
            ).hexdigest(), 16) % len(candidates)
            fold = int(candidates[tie])
            folds[row] = fold
            fold_size[fold] += 1
    if np.any(folds < 0) or fold_size.max() - fold_size.min() > 1:
        raise AssertionError("design-only event folds are not balanced")
    rows = [{
        "train_event_local": int(index), "event_id": identifiers[index],
        "fold": int(folds[index]),
        "log_mmi6_exposure": float(exposure_array[index]),
        "nonempty_polygon_count": int(count_array[index]),
        "design_stratum": int(strata[index]),
    } for index in range(len(train))]
    metadata = {
        "uses_outcomes": False, "seed": int(seed),
        "n_folds": int(n_folds), "fold_counts": fold_size.tolist(),
        "exposure_quartile_edges": exposure_edges.tolist(),
        "polygon_count_quartile_edges": count_edges.tolist(),
        "rows": rows, "fold_sha256": sha256_array(folds),
    }
    return folds, metadata


def _rank_gate(
        ranks: np.ndarray, posterior_sd: np.ndarray,
        prior_sd: np.ndarray,
) -> dict:
    rows, failures = [], []
    for column, name in enumerate(T_PARAM_NAMES[:ranks.shape[1]]):
        value = ranks[:, column]
        histogram = np.histogram(value, bins=np.linspace(0, 1, 11))[0]
        coverage90 = float(np.mean((value >= 0.05) & (value <= 0.95)))
        scale_ratio = float(np.median(
            posterior_sd[:, column] / max(prior_sd[column], 1e-12)))
        row = {
            "parameter": name, "mean_rank": float(value.mean()),
            "rank_sd": float(value.std()), "coverage90": coverage90,
            "occupied_bins": int(np.sum(histogram > 0)),
            "rank_histogram": histogram.tolist(),
            "median_posterior_sd_over_prior_sd": scale_ratio,
        }
        # These are deliberately broad gross-miscalibration gates, not a
        # claim that passing proves exact rank uniformity.  At n=200 a
        # calibrated rank has SE(mean) about 0.020 and SE(coverage90) about
        # 0.021, so the limits below have negligible false-fail probability
        # while rejecting materially biased/collapsed amortisers.
        if row["occupied_bins"] < 5:
            failures.append(f"{name}: fewer than 5 occupied rank bins")
        if abs(row["mean_rank"] - 0.5) > 0.20:
            failures.append(f"{name}: absolute mean-rank bias exceeds 0.20")
        if coverage90 < 0.60:
            failures.append(f"{name}: coverage90 below 0.60")
        if not math.isfinite(scale_ratio) or scale_ratio < 1e-3:
            failures.append(f"{name}: posterior scale collapse")
        rows.append(row)
    return {
        "passed": not failures, "hard_failures": failures,
        "aggregate_coverage": {
            f"central_{int(level * 100)}": float(np.mean(
                (ranks >= (1.0 - level) / 2.0)
                & (ranks <= 1.0 - (1.0 - level) / 2.0)))
            for level in (0.50, 0.80, 0.90, 0.95)
        },
        "per_parameter": rows,
        "thresholds_are_gross_miscalibration_only": {
            "minimum_occupied_bins": 5,
            "maximum_absolute_mean_rank_from_half": 0.20,
            "minimum_coverage90": 0.60,
            "minimum_scale_ratio": 1e-3,
        },
    }


@torch.no_grad()
def simulation_sbc_regime(
        model: EventMaskNPE, prior, simulator, *, regime: str,
        n_sbc: int, n_posterior: int, theta_seed: int,
        simulator_seed: int, mask_seed: int, posterior_seed: int,
        device: str | torch.device,
        progress: Callable[[str], None] | None = None,
) -> dict:
    """Independent-stream simulation SBC for full or one-event-masked contexts."""

    if regime not in {"full", "loo"}:
        raise ValueError("SBC regime must be full or loo")
    seeds = (theta_seed, simulator_seed, mask_seed, posterior_seed)
    if len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("SBC theta/simulator/mask/posterior streams must differ")
    if n_sbc < 20 or n_posterior < 50:
        raise ValueError("SBC requires at least 20 observations and 50 draws")
    torch.manual_seed(int(theta_seed))
    theta = prior.sample(int(n_sbc)).cpu()
    simulated = simulator.simulate(
        theta, subset="Train", seed=int(simulator_seed))
    n_events = simulated["total"].shape[1]
    mask = torch.ones(n_sbc, n_events, dtype=torch.bool)
    masked_event = np.full(n_sbc, -1, dtype=np.int64)
    if regime == "loo":
        generator = torch.Generator(device="cpu").manual_seed(int(mask_seed))
        selected = torch.randint(
            n_events, (n_sbc,), generator=generator)
        mask[torch.arange(n_sbc), selected] = False
        masked_event = selected.numpy()
    posterior_generator = torch.Generator(device="cpu")
    posterior_generator.manual_seed(int(posterior_seed))
    model = model.to(device).eval()
    ranks = np.empty((n_sbc, theta.shape[1]), dtype=np.float64)
    posterior_sd = np.empty_like(ranks)
    for row in range(n_sbc):
        draws = model.sample_with_generator(
            n_posterior, simulated["poly"][row:row + 1].to(device),
            simulated["total"][row:row + 1].to(device),
            mask[row:row + 1].to(device), posterior_generator)
        ranks[row] = (draws < theta[row]).double().mean(0).numpy()
        posterior_sd[row] = draws.double().std(0, unbiased=False).numpy()
        if progress is not None and (row + 1) % 20 == 0:
            progress(f"simulation SBC {regime}: {row + 1}/{n_sbc}")
    model.cpu().eval()
    prior_sd = theta.double().std(0, unbiased=False).numpy()
    return {
        "regime": regime, "n_sbc": int(n_sbc),
        "n_posterior": int(n_posterior),
        "theta_seed": int(theta_seed),
        "simulator_seed": int(simulator_seed),
        "mask_seed": int(mask_seed),
        "posterior_seed": int(posterior_seed),
        "streams_distinct": True,
        "masked_event_sha256": sha256_array(masked_event),
        "mask_sha256": sha256_array(mask.numpy()),
        "rank_sha256": sha256_array(ranks),
        "gate": _rank_gate(ranks, posterior_sd, prior_sd),
    }


def train_eventmask_npe(
        model: EventMaskNPE, theta: torch.Tensor,
        polygon_x: torch.Tensor, event_x: torch.Tensor,
        training_index: np.ndarray, validation_index: np.ndarray, *,
        device: str | torch.device, schedule_seed: int,
        minibatch_seed: int, validation_mask_seed: int,
        context_permutation_seed: int,
        batch_size: int = 512, learning_rate: float = 5e-4,
        max_epochs: int = 300, patience: int = 20,
        verbose: bool = True,
) -> tuple[dict, dict]:
    """Train with exact 50:50 full/LOO contexts and frozen validation masks."""

    if len({int(schedule_seed), int(minibatch_seed),
            int(validation_mask_seed), int(context_permutation_seed)}) != 4:
        raise ValueError(
            "training mask/minibatch/validation/permutation streams must differ")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but unavailable")
    training = torch.as_tensor(training_index, dtype=torch.long)
    validation = torch.as_tensor(validation_index, dtype=torch.long)
    if len(torch.unique(torch.cat((training, validation)))) \
            != len(training) + len(validation):
        raise ValueError("simulation training/validation rows overlap")
    model.embedding.set_standardisation(
        polygon_x[training], event_x[training])
    z, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(z[training])
    n_events = event_x.shape[1]
    validation_generator = torch.Generator(device="cpu")
    validation_generator.manual_seed(int(validation_mask_seed))
    validation_mask, validation_mask_audit = exact_half_mask_schedule(
        len(validation), n_events, validation_generator)

    model.to(dev)
    theta_d = theta.to(dev)
    polygon_d = polygon_x.to(dev)
    event_d = event_x.to(dev)
    validation_d = validation.to(dev)
    validation_mask_d = validation_mask.to(dev)
    validation_local = torch.arange(len(validation), dtype=torch.long)

    def validation_nll(
            target_local: torch.Tensor,
            context_local: torch.Tensor,
    ) -> float:
        """NLL for validation theta rows under corresponding context rows."""

        if target_local.shape != context_local.shape:
            raise ValueError("target/context validation mappings differ in shape")
        loss_sum, count = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(target_local), 4096):
                target_position = target_local[start:start + 4096].to(dev)
                context_position = context_local[start:start + 4096].to(dev)
                target_rows = validation_d[target_position]
                context_rows = validation_d[context_position]
                loss = -model.log_prob(
                    theta_d[target_rows], polygon_d[context_rows],
                    event_d[context_rows], validation_mask_d[context_position])
                loss_sum += float(loss.sum().cpu())
                count += len(target_rows)
        if count == 0:
            raise ValueError("empty validation NLL request")
        return loss_sum / count

    model.eval()
    initial_validation = validation_nll(validation_local, validation_local)
    schedule_generator = torch.Generator(device="cpu")
    schedule_generator.manual_seed(int(schedule_seed))
    minibatch_generator = torch.Generator(device="cpu")
    minibatch_generator.manual_seed(int(minibatch_seed))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=8)
    best = initial_validation
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    history = {
        "train": [], "validation": [],
        "initial_validation": float(initial_validation),
    }
    epoch_mask_hashes = []
    for epoch in range(int(max_epochs)):
        started = time.time()
        model.train()
        epoch_mask, epoch_audit = exact_half_mask_schedule(
            len(training), n_events, schedule_generator)
        epoch_mask_hashes.append(epoch_audit["mask_sha256"])
        order = torch.randperm(len(training), generator=minibatch_generator)
        total_loss, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            local = order[start:start + batch_size]
            rows = training[local].to(dev)
            mask = epoch_mask[local].to(dev)
            loss = -model.log_prob(
                theta_d[rows], polygon_d[rows], event_d[rows], mask).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite Phase-16 loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(rows)
            seen += len(rows)
        train_loss = total_loss / seen
        model.eval()
        validation_loss = validation_nll(validation_local, validation_local)
        scheduler.step(validation_loss)
        history["train"].append(train_loss)
        history["validation"].append(validation_loss)
        if validation_loss < best - 1e-4:
            best, best_state, bad = validation_loss, copy.deepcopy(
                model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or bad >= patience):
            print(
                f"epoch {epoch:3d} mask-NPE train {train_loss:.4f} "
                f"val {validation_loss:.4f} best {best:.4f} bad {bad} "
                f"[{time.time()-started:.1f}s]", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)

    # A marginal-prior sampler is perfectly rank-calibrated under
    # prior-predictive SBC while ignoring x entirely.  Require the fitted flow
    # to score held-out theta better with its own context than with a
    # deterministic derangement of contexts, separately for full and LOO
    # regimes.  Context rows and their masks travel together.
    permutation_generator = torch.Generator(device="cpu")
    permutation_generator.manual_seed(int(context_permutation_seed))
    context_mapping = validation_local.clone()
    regime_rows = {
        "full": torch.nonzero(
            validation_mask.all(dim=1), as_tuple=False).flatten(),
        "loo": torch.nonzero(
            (~validation_mask).sum(dim=1) == 1,
            as_tuple=False).flatten(),
    }
    context_rows = {}
    for regime, target in regime_rows.items():
        if len(target) < 2:
            raise RuntimeError(
                f"context-dependence gate needs two {regime} validation rows")
        order = torch.randperm(len(target), generator=permutation_generator)
        source_position = torch.empty_like(order)
        source_position[order] = order.roll(1)
        source = target[source_position]
        if torch.any(source == target):
            raise AssertionError("validation context permutation has fixed points")
        context_mapping[target] = source
        context_rows[regime] = source

    context_results = {}
    context_failures = []
    for regime, target in regime_rows.items():
        correct = validation_nll(target, target)
        mismatched = validation_nll(target, context_rows[regime])
        margin = mismatched - correct
        passed = bool(math.isfinite(margin) and margin >= MIN_CONTEXT_NLL_MARGIN)
        if not passed:
            context_failures.append(
                f"{regime}: mismatched-minus-correct NLL {margin:.6g} "
                f"below {MIN_CONTEXT_NLL_MARGIN}")
        context_results[regime] = {
            "rows": int(len(target)), "correct_context_nll": float(correct),
            "mismatched_context_nll": float(mismatched),
            "mismatched_minus_correct_nll": float(margin), "passed": passed,
        }

    model.cpu().eval()
    history["best_validation"] = float(best)
    history["epochs_run"] = len(history["train"])
    history["validation_improvement"] = float(initial_validation - best)
    history["validation_learning_gate"] = {
        "passed": bool(best < initial_validation - MIN_VALIDATION_IMPROVEMENT),
        "minimum_improvement": MIN_VALIDATION_IMPROVEMENT,
        "initial_nll": float(initial_validation), "best_nll": float(best),
    }
    audit = {
        "context_distribution": {
            "full_fraction": MASK_FULL_FRACTION,
            "loo_fraction": MASK_LOO_FRACTION,
            "loo_event_selection": "uniform over 113 train events",
        },
        "masked_event_total_excluded_from_event_and_global_pooling": True,
        "masked_event_polygons_excluded_from_polygon_and_global_pooling": True,
        "schedule_seed": int(schedule_seed),
        "minibatch_seed": int(minibatch_seed),
        "validation_mask_seed": int(validation_mask_seed),
        "context_permutation_seed": int(context_permutation_seed),
        "validation_mask": validation_mask_audit,
        "validation_context_dependence": {
            "passed": not context_failures,
            "minimum_mismatched_minus_correct_nll": MIN_CONTEXT_NLL_MARGIN,
            "permutation_has_no_fixed_points": True,
            "context_local_index_sha256": sha256_array(
                context_mapping.numpy()),
            "hard_failures": context_failures,
            "regimes": context_results,
        },
        "epoch_mask_hashes": epoch_mask_hashes,
        "standardisation": "simulation-training rows only; no real outcomes",
    }
    return history, audit


def save_eventmask_model(
        model: EventMaskNPE, name: str, metadata: dict,
) -> Path:
    transform = model.flow.transform
    bounds = {int(index): (float(transform.lo[index]),
                           float(transform.hi[index]))
              for index in torch.where(transform.is_unif)[0]}
    path = CACHE_DIR / f"{name}.pt"
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "kind": "phase16_eventmask_student_npe",
        "schema_version": MASK_SCHEMA_VERSION,
        "state": model.state_dict(), "subset": model.subset,
        "hparams": model.hparams, "bounds": bounds,
        "metadata": metadata,
    }, temporary)
    temporary.replace(path)
    return path


def load_eventmask_model(events: Sequence, name: str) -> EventMaskNPE:
    checkpoint = torch.load(
        CACHE_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("kind") != "phase16_eventmask_student_npe":
        raise ValueError(f"{name} is not a Phase-16 event-mask NPE")
    transform = ParamTransform(
        checkpoint["hparams"]["dim"], checkpoint["bounds"])
    model = EventMaskNPE(
        events, subset=checkpoint["subset"], transform=transform,
        **checkpoint["hparams"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()
