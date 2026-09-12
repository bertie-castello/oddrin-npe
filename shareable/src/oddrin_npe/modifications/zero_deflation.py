"""A minimal zero-deflation/reporting channel for the Student-t simulator.

The corrected Phase-11 posterior-predictive screen has one 1--99% failure:
the fitted simulator produces too many zero-death *multi-polygon* training
events.  It does not show an extreme ``top_share`` (q=0.876), so this module
does not alter concentration, tails, or positive counts.

For a base-simulated event total ``T_e`` in the corrected screen's fixed
stratum (at least two non-empty polygons), and ``pi_z in [0, .8]``::

    if T_e == 0, independently report one death with probability pi_z.

The same one count is added to the event total and to exactly one non-empty
polygon.  That polygon is fixed before inference using design information
only: the polygon with greatest sum of ``round(population) * max_hazard_MMI``
over its cells, with the lowest polygon index breaking ties.  This allocates a
putative report to the largest population-weighted shaking exposure, never to
an empty polygon, and never uses observed deaths.  Selecting one polygon also
avoids duplicating the injected report where administrative polygons overlap.

This is a *reporting* channel, not a claim that mortality is structurally
zero-inflated.  It is exactly nested in :class:`StudentTSimulator` at pi_z=0.
Single-polygon events are never eligible.  Because the channel only changes
base-zero events in the exact diagnostic stratum, all positive simulated
counts and their tail/concentration structure are left intact.

The bank transformation uses two local RNG streams: one for drawing pi_z and
one for Bernoulli reports.  Neither stream mutates PyTorch's global RNG.  The
simulator wrapper likewise derives a reporting seed distinct from the base
simulator seed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..core.config import CACHE_DIR, LOG_OFFSET, PARAM_NAMES, UNIFORM_BOUNDS
from ..core.embedding import HierarchicalEmbedding
from ..core.flows import ParamTransform
from ..simulation.robust import (ExtraParamPrior, NU_MAX, NU_MIN, StudentTSimulator)


PI_Z_MAX = 0.8
PI_Z_INDEX = 13
ZERO_HURDLE_DIM = 14
ZERO_HURDLE_PARAM_NAMES = PARAM_NAMES + ["nu", "pi_z"]
ZERO_HURDLE_BOUNDS = {
    **UNIFORM_BOUNDS,
    12: (NU_MIN, NU_MAX),
    PI_Z_INDEX: (0.0, PI_Z_MAX),
}

# Intentionally unrelated streams.  Scripts may override and record them.
BANK_PI_SEED = 11_031
BANK_REPORT_SEED = 29_113
SIM_REPORT_SEED = 73_019
_MAX_SEED = 2**63 - 1


class ZeroHurdlePrior(ExtraParamPrior):
    """Student-t base (13 parameters) plus pi_z ~ Uniform(0, 0.8)."""

    def __init__(self):
        super().__init__(kind="uniform", a=0.0, b=PI_Z_MAX)


def corrected_dead_event_share(
        log_poly: torch.Tensor, nonempty_mask: torch.Tensor,
        nonempty_event_index: torch.Tensor, n_events: int | None = None,
) -> torch.Tensor:
    """Exact corrected Phase-11 dead-event-share logit.

    ``nonempty_mask`` addresses the full polygon input axis, while
    ``nonempty_event_index`` maps its retained columns to event indices.  An
    event enters the denominator iff it has at least two retained polygons.
    It is alive iff the sum of its polygon counts is greater than 0.5.  The
    screen's historical smoothing is retained exactly: probabilities are
    clamped to ``[0.5/K, 1-0.5/K]``, where K is the number of non-empty polygon
    observations (not the number of eligible events).

    The computation deliberately uses float64.  Inputs are conditioning data,
    not differentiable parameters, and float64 reproduces the screen value
    while remaining negligible beside the neural embedding.
    """

    if log_poly.ndim == 1:
        log_poly = log_poly[None, :]
    mask = torch.as_tensor(nonempty_mask, dtype=torch.bool,
                           device=log_poly.device)
    ev = torch.as_tensor(nonempty_event_index, dtype=torch.long,
                         device=log_poly.device)
    if mask.shape != (log_poly.shape[1],):
        raise ValueError("nonempty_mask must address the full polygon axis")
    kept = log_poly[:, mask]
    if ev.shape != (kept.shape[1],):
        raise ValueError("nonempty_event_index must map retained polygons")
    if n_events is None:
        n_events = int(ev.max()) + 1 if len(ev) else 0
    if n_events <= 0 or not len(ev):
        raise ValueError("dead_event_share requires non-empty polygons")

    y = (kept.to(torch.float64).exp() - LOG_OFFSET).clamp_min(0.0)
    counts = torch.bincount(ev, minlength=n_events)
    multi = counts >= 2
    # Avoid a GPU synchronization in every training batch.  Embedding designs
    # are validated on CPU at construction/test time; this guard remains for
    # standalone CPU diagnostic calls.
    if multi.device.type == "cpu" and not bool(multi.any()):
        raise ValueError("dead_event_share requires a multi-polygon event")
    sums = torch.zeros(y.shape[0], n_events, dtype=torch.float64,
                       device=log_poly.device)
    sums.index_add_(1, ev, y)
    alive = (sums > 0.5) & multi[None, :]
    p_dead = 1.0 - alive.to(y.dtype).sum(1) / multi.sum().to(y.dtype)
    lo = 0.5 / y.shape[1]
    p_dead = p_dead.clamp(lo, 1.0 - lo)
    return torch.log(p_dead / (1.0 - p_dead))


class ExplicitDeadSummaryEmbedding(nn.Module):
    """Hierarchical context plus the exact corrected dead-event statistic.

    The original 128-dimensional :class:`HierarchicalEmbedding` is preserved
    without architectural changes.  One scalar is appended after its global
    pooling, yielding a 129-dimensional flow context.  Its mean and standard
    deviation are fitted in :meth:`set_standardisation`; because ``train_npe``
    calls that method with only its training partition, validation rows cannot
    leak into this scalar normalization.
    """

    def __init__(self, events, subset="Train", base_d_out=128,
                 use_poly=True, event_channels=1):
        super().__init__()
        if not use_poly:
            raise ValueError("explicit dead-event summary requires polygons")
        self.base = HierarchicalEmbedding(
            events, subset=subset, d_out=base_d_out, use_poly=use_poly,
            event_channels=event_channels)
        self.base_d_out = int(base_d_out)
        self.d_out = self.base_d_out + 1
        self.register_buffer("dead_summary_mean",
                             torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("dead_summary_std",
                             torch.tensor(1.0, dtype=torch.float64))

    def raw_dead_summary(self, poly_x):
        return corrected_dead_event_share(
            poly_x, self.base.keep_poly, self.base.poly_event,
            self.base.n_events)

    def set_standardisation(self, poly_x, event_x):
        self.base.set_standardisation(poly_x, event_x)
        raw = self.raw_dead_summary(poly_x)
        self.dead_summary_mean.copy_(raw.mean())
        self.dead_summary_std.copy_(raw.std().clamp_min(1e-6))

    def forward(self, poly_x, event_x):
        ctx = self.base(poly_x, event_x)
        raw = self.raw_dead_summary(poly_x)
        z = ((raw - self.dead_summary_mean) / self.dead_summary_std)
        return torch.cat([ctx, z[:, None].to(ctx.dtype)], dim=1)


def build_zero_hurdle_npe(events, *, explicit_dead_summary=True,
                          subset="Train", use_poly=True, **kwargs):
    """Construct the 14-D NPE with the matching 128- or 129-D context."""

    from ..strategies.npe import NPEModel
    transform = kwargs.pop(
        "transform", ParamTransform(ZERO_HURDLE_DIM, ZERO_HURDLE_BOUNDS))
    if explicit_dead_summary:
        if "d_ctx" in kwargs and kwargs["d_ctx"] != 129:
            raise ValueError("explicit summary requires d_ctx=129")
        kwargs["d_ctx"] = 129
        event_channels = int(kwargs.get("event_channels", 1))
        embedding = ExplicitDeadSummaryEmbedding(
            events, subset=subset, base_d_out=128, use_poly=use_poly,
            event_channels=event_channels)
    else:
        if "d_ctx" in kwargs and kwargs["d_ctx"] != 128:
            raise ValueError("summary ablation requires d_ctx=128")
        kwargs["d_ctx"] = 128
        embedding = None
    return NPEModel(
        events, subset=subset, use_poly=use_poly, dim=ZERO_HURDLE_DIM,
        transform=transform, embedding=embedding, **kwargs)


def load_zero_hurdle_model(events, name: str | None = None, *, path=None):
    """Load a custom zero-hurdle checkpoint without changing core ``npe.py``.

    Core ``load_model`` cannot infer this custom embedding from its historical
    ``multi`` boolean, so zero-hurdle consumers must use this helper.  Both the
    default explicit-summary checkpoint and the 128-D ablation are supported.
    """

    ckpt = torch.load(path or CACHE_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    meta = ckpt.get("meta", {})
    cfg = meta.get("embedding", {})
    kind = cfg.get("type")
    if kind not in {"hierarchical_plus_dead_event_share", "hierarchical"}:
        raise ValueError(
            f"{name} is not a recognized zero-hurdle checkpoint; embedding "
            f"metadata was {cfg!r}")
    explicit = kind == "hierarchical_plus_dead_event_share"
    tr = ParamTransform(ckpt["hparams"]["dim"], ckpt["bounds"])
    hp = dict(ckpt["hparams"])
    # build_zero_hurdle_npe fixes these from the recorded embedding type.
    hp.pop("dim", None)
    hp.pop("d_ctx", None)
    model = build_zero_hurdle_npe(
        events, explicit_dead_summary=explicit, subset=ckpt["subset"],
        use_poly=ckpt["use_poly"], transform=tr, **hp)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model


@dataclass(frozen=True)
class AllocationDesign:
    """Fixed target polygon (concatenated subset coordinates) per event."""

    target: torch.Tensor
    score: torch.Tensor
    eligible_event: torch.Tensor
    event_names: tuple[str, ...]
    subset: str
    rule: str = "max sum(round(population) * max_hazard_MMI), non-empty only"

    @property
    def digest(self) -> str:
        rows = zip(self.target.tolist(), self.eligible_event.tolist())
        payload = ",".join(f"{target}:{int(eligible)}"
                           for target, eligible in rows).encode("ascii")
        return hashlib.sha256(payload).hexdigest()

    def metadata(self) -> dict:
        return {
            "subset": self.subset,
            "rule": self.rule,
            "tie_break": "lowest within-event polygon index",
            "uses_observed_outcomes": False,
            "n_events": len(self.event_names),
            "n_eligible_multi_nonempty": int(self.eligible_event.sum()),
            "target_sha256": self.digest,
            "score_min": float(self.score.min()) if len(self.score) else None,
            "score_median": (float(self.score.median())
                             if len(self.score) else None),
            "score_max": float(self.score.max()) if len(self.score) else None,
        }


def allocation_design(events, subset: str = "Train") -> AllocationDesign:
    """Precompute one scientifically defensible non-empty polygon per event.

    The returned indices address the concatenated polygon axis for ``subset``.
    Events without any non-empty polygon are rejected rather than silently
    assigning a report to a structural-empty polygon.
    """

    if subset not in {"Train", "Test", "All"}:
        raise ValueError("subset must be 'Train', 'Test', or 'All'")
    target, scores, eligible, names = [], [], [], []
    offset = 0
    for event in events:
        if subset != "All" and event.flag != subset:
            continue
        nonempty = [p for p, idx in enumerate(event.poly_cell_idx)
                    if len(idx) > 0]
        if not nonempty:
            raise ValueError(
                f"{event.name} has no non-empty polygon; zero-hurdle report "
                "cannot be allocated safely")

        # Max over hazards is the same fixed exposure reduction used by the
        # project's polygon diagnostics.  -inf cells cannot win a sum; the
        # data currently guarantee at least one covered hazard per exposed
        # cell, but nan_to_num makes the design finite under future exports.
        mmi = torch.nan_to_num(event.haz_mmi, nan=-torch.inf).max(1).values
        mmi = torch.nan_to_num(mmi, nan=0.0, neginf=0.0, posinf=0.0)
        pop = event.pop.round().clamp_min(0.0)
        candidates = []
        for p in nonempty:
            idx = event.poly_cell_idx[p]
            candidates.append(float((pop[idx] * mmi[idx]).sum()))
        # Python max returns the first maximum, hence the documented stable
        # lowest-index tie break because nonempty is in polygon order.
        j = max(range(len(nonempty)), key=candidates.__getitem__)
        p = nonempty[j]
        target.append(offset + p)
        scores.append(candidates[j])
        eligible.append(len(nonempty) >= 2)
        names.append(event.name)
        offset += event.n_poly

    return AllocationDesign(
        target=torch.tensor(target, dtype=torch.long),
        score=torch.tensor(scores, dtype=torch.float64),
        eligible_event=torch.tensor(eligible, dtype=torch.bool),
        event_names=tuple(names), subset=subset)


def _normalise_pi(pi_z, n: int, dtype: torch.dtype) -> torch.Tensor:
    pi = torch.as_tensor(pi_z, dtype=dtype, device="cpu")
    if pi.ndim == 0:
        pi = pi.expand(n)
    elif pi.ndim == 2 and pi.shape[1] == 1:
        pi = pi[:, 0]
    if pi.shape != (n,):
        raise ValueError(f"pi_z must be scalar, ({n},), or ({n},1); got {pi.shape}")
    if not bool(((pi >= 0.0) & (pi <= 1.0)).all()):
        raise ValueError("pi_z must lie in [0, 1]")
    return pi


def apply_zero_hurdle_counts(
        total: torch.Tensor, poly: torch.Tensor, pi_z,
        target: torch.Tensor, *, generator: torch.Generator,
        eligible_event: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the channel to count-scale tensors without mutating the inputs.

    Returns ``(total_aug, poly_aug, injected)``.  ``injected`` is a B x E bool
    tensor.  Exactly one polygon count and its event total increase by one for
    every true element; no positive-total event can change.
    """

    if total.ndim != 2 or poly.ndim != 2:
        raise ValueError("total and poly must both be 2-D")
    if total.device.type != "cpu" or poly.device.type != "cpu":
        raise ValueError("reporting transform expects CPU tensors")
    if total.shape[0] != poly.shape[0]:
        raise ValueError("total and poly batch sizes differ")
    target = torch.as_tensor(target, dtype=torch.long, device="cpu")
    if target.shape != (total.shape[1],):
        raise ValueError("target must contain one polygon index per event")
    if len(target) and (int(target.min()) < 0 or int(target.max()) >= poly.shape[1]):
        raise ValueError("target contains an out-of-range polygon index")
    if len(torch.unique(target)) != len(target):
        raise ValueError("each event must target a distinct polygon column")

    if eligible_event is None:
        eligible_event = torch.ones(total.shape[1], dtype=torch.bool)
    eligible_event = torch.as_tensor(eligible_event, dtype=torch.bool,
                                     device="cpu")
    if eligible_event.shape != (total.shape[1],):
        raise ValueError("eligible_event must contain one flag per event")
    pi = _normalise_pi(pi_z, total.shape[0], total.dtype)
    eligible = (total == 0) & eligible_event[None, :]
    u = torch.rand(total.shape, generator=generator, dtype=total.dtype)
    injected = eligible & (u < pi[:, None])

    total_aug = total.clone()
    poly_aug = poly.clone()
    add = injected.to(total.dtype)
    total_aug.add_(add)
    poly_aug.scatter_add_(1, target[None, :].expand(total.shape[0], -1), add)
    return total_aug, poly_aug, injected


def counts_from_log(x: torch.Tensor) -> torch.Tensor:
    """Recover integer counts from float log(count+10) bank storage."""

    return (x.exp() - LOG_OFFSET).clamp_min(0.0).round()


def augment_log_bank(
        poly_log: torch.Tensor, total_log: torch.Tensor, target: torch.Tensor,
        *, eligible_event: torch.Tensor | None = None,
        pi_z: torch.Tensor | None = None,
        pi_seed: int = BANK_PI_SEED,
        reporting_seed: int = BANK_REPORT_SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Post-hoc transform an existing Student-t bank on log(count+10) scale.

    ``pi_z`` is sampled from its prior with a private generator when omitted.
    Report Bernoulli draws use a second private generator, so changing the
    parameter seed cannot perturb reporting noise conditional on fixed pi_z.
    """

    if poly_log.device.type != "cpu" or total_log.device.type != "cpu":
        raise ValueError("saved bank tensors must be on CPU")
    n = total_log.shape[0]
    if pi_z is None:
        g_pi = torch.Generator(device="cpu").manual_seed(int(pi_seed))
        pi = PI_Z_MAX * torch.rand(n, generator=g_pi, dtype=total_log.dtype)
    else:
        pi = _normalise_pi(pi_z, n, total_log.dtype).clone()

    poly = counts_from_log(poly_log)
    total = counts_from_log(total_log)
    g_report = torch.Generator(device="cpu").manual_seed(int(reporting_seed))
    eligible_mask = (torch.ones(total.shape[1], dtype=torch.bool)
                     if eligible_event is None else
                     torch.as_tensor(eligible_event, dtype=torch.bool,
                                     device="cpu"))
    total_aug, poly_aug, injected = apply_zero_hurdle_counts(
        total, poly, pi, target, generator=g_report,
        eligible_event=eligible_mask)
    info = {
        "pi_seed": int(pi_seed),
        "reporting_seed": int(reporting_seed),
        "n_rows": n,
        "eligible_zero_event_cells": int(
            ((total == 0) & eligible_mask[None, :]).sum()),
        "injected_event_cells": int(injected.sum()),
        "pi_mean": float(pi.mean()),
        "pi_sd": float(pi.std()) if n > 1 else 0.0,
    }
    # Preserve every untouched bank entry bit-for-bit.  Recomputing
    # ``log(exp(x)-10+10)`` over the whole float32 bank is not an identity at
    # very large counts: a handful of unchanged polygons can round one death
    # away after the round trip.  Besides tripping conservation checks, that
    # would violate exact nesting at pi_z=0.  Only write coordinates that
    # actually received the new report.
    total_log_aug = total_log.clone()
    total_log_aug[injected] = torch.log(total_aug[injected] + LOG_OFFSET)
    target_cpu = torch.as_tensor(target, dtype=torch.long, device="cpu")
    poly_changed = torch.zeros_like(poly_aug, dtype=torch.bool)
    poly_changed.scatter_(
        1, target_cpu[None, :].expand(n, -1), injected)
    poly_log_aug = poly_log.clone()
    poly_log_aug[poly_changed] = torch.log(
        poly_aug[poly_changed] + LOG_OFFSET)
    return pi[:, None], poly_log_aug, total_log_aug, info


def _derived_reporting_seed(base_seed: int, stream_seed: int) -> int:
    """Deterministically mix, without equating, base and reporting streams."""

    return (int(base_seed) + 1_000_003 * int(stream_seed)) % _MAX_SEED


class ZeroHurdleStudentTSimulator:
    """Student-t mortality simulator followed by the zero-reporting channel."""

    def __init__(self, events, *, device=None,
                 reporting_seed: int = SIM_REPORT_SEED):
        self.events = events
        self.base = StudentTSimulator(events, device=device)
        self.n_base = 13
        self.reporting_seed = int(reporting_seed)
        self._report_generator = torch.Generator(device="cpu")
        self._report_generator.manual_seed(self.reporting_seed)
        self._alloc = {s: allocation_design(events, s)
                       for s in ("Train", "Test", "All")}

    @property
    def device(self):
        return self.base.device

    def allocation(self, subset="Train") -> AllocationDesign:
        return self._alloc[subset]

    def reset_rng_buffers(self):
        self.base.reset_rng_buffers()

    def reset_reporting_rng(self, seed: int | None = None):
        self._report_generator.manual_seed(
            self.reporting_seed if seed is None else int(seed))

    def simulate(self, theta: torch.Tensor, subset: str = "Train",
                 seed: int | None = None, log_scale: bool = True):
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.shape[1] < ZERO_HURDLE_DIM:
            raise ValueError("zero-hurdle theta must have 14 columns")

        # Base randomness is generated first and is controlled only by seed.
        # The report generator is local CPU state and cannot perturb it.
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        if seed is None:
            g_report = self._report_generator
        else:
            g_report = torch.Generator(device="cpu").manual_seed(
                _derived_reporting_seed(seed, self.reporting_seed))
        total, poly, injected = apply_zero_hurdle_counts(
            out["total"], out["poly"], theta[:, PI_Z_INDEX].detach().cpu(),
            self._alloc[subset].target, generator=g_report,
            eligible_event=self._alloc[subset].eligible_event)
        if log_scale:
            total = torch.log(total + LOG_OFFSET)
            poly = torch.log(poly + LOG_OFFSET)
        return {"total": total, "poly": poly,
                "event_index": out["event_index"], "injected": injected}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)


def run_exact_tests(events=None, device="cpu") -> dict:
    """Deterministic invariant tests used by ``phase11_zerohurdle --self-test``.

    Passing events additionally tests exact pi_z=0 nesting against the real
    Student-t simulator on the smallest event, without starting training.
    """

    # Artificial counts exercise every branch and permit pi=1 for certainty.
    total = torch.tensor([[0., 3., 0.], [0., 0., 2.]])
    poly = torch.tensor([[0., 0., 2., 1., 0., 0.],
                         [0., 0., 0., 0., 2., 0.]])
    target = torch.tensor([1, 3, 5])
    eligible = torch.tensor([True, False, True])
    g = torch.Generator().manual_seed(1)
    ta, pa, inj = apply_zero_hurdle_counts(
        total, poly, torch.ones(2), target, generator=g,
        eligible_event=eligible)
    expected = (total == 0) & eligible[None, :]
    assert torch.equal(inj, expected)
    assert torch.equal(ta - total, expected.float())
    delta = pa - poly
    expected_poly = torch.zeros_like(poly).scatter_add(
        1, target[None, :].expand(2, -1), expected.float())
    assert torch.equal(delta, expected_poly)
    assert torch.equal(ta[total > 0], total[total > 0])

    # Bank transform: exact null, repeatability, count conservation, and two
    # truly separate streams (pi_seed is irrelevant when pi is supplied).
    big_total = torch.zeros(64, 3)
    big_poly = torch.zeros(64, 6)
    lt = torch.log(big_total + LOG_OFFSET)
    lp = torch.log(big_poly + LOG_OFFSET)
    fixed_pi = torch.full((64,), 0.5)
    all_multi = torch.ones(3, dtype=torch.bool)
    a = augment_log_bank(lp, lt, target, eligible_event=all_multi,
                         pi_z=fixed_pi,
                         pi_seed=2, reporting_seed=3)
    b = augment_log_bank(lp, lt, target, eligible_event=all_multi,
                         pi_z=fixed_pi,
                         pi_seed=999, reporting_seed=3)
    c = augment_log_bank(lp, lt, target, eligible_event=all_multi,
                         pi_z=fixed_pi,
                         pi_seed=2, reporting_seed=4)
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert not torch.equal(a[2], c[2])
    null = augment_log_bank(lp, lt, target, eligible_event=all_multi,
                            pi_z=torch.zeros(64),
                            reporting_seed=5)
    assert torch.equal(null[1], lp) and torch.equal(null[2], lt)
    # Exact null nesting must hold for arbitrary saved float values, not only
    # log(10), which happens to survive an exp/log round trip on many builds.
    lp_arbitrary = lp.clone()
    lp_arbitrary[0, 0] = 12.345678
    null_arbitrary = augment_log_bank(
        lp_arbitrary, lt, target, eligible_event=all_multi,
        pi_z=torch.zeros(64), reporting_seed=5)
    assert torch.equal(null_arbitrary[1], lp_arbitrary)
    torch.manual_seed(991)
    global_before = torch.random.get_rng_state().clone()
    augment_log_bank(lp, lt, target, eligible_event=all_multi,
                     pi_seed=101, reporting_seed=102)
    assert torch.equal(global_before, torch.random.get_rng_state())
    da = counts_from_log(a[2]) - big_total
    dpa = counts_from_log(a[1]) - big_poly
    assert torch.equal(da.sum(1), dpa.sum(1))

    result = {
        "artificial_exact_nesting": True,
        "artificial_count_conservation": True,
        "bank_rng_repeatable_and_separate": True,
        "bank_rng_does_not_mutate_global_stream": True,
    }

    if events is not None:
        # The custom embedding must expose the exact corrected screen value,
        # not a neural approximation to it.  This is the value independently
        # produced by phase6_sumscreen for the current training observation.
        from ..core.data import observed_vectors
        _, observed_poly, _, _, _, train_poly = observed_vectors(events)
        observed_train_poly = observed_poly[train_poly][None, :]
        emb = ExplicitDeadSummaryEmbedding(events, subset="Train")
        observed_summary = emb.raw_dead_summary(observed_train_poly)
        phase6_value = -1.128465251817791
        assert abs(float(observed_summary) - phase6_value) < 1e-12

        # Controlled removal of zero events: start with every eligible event
        # dead, then make 1, half, and all of them alive by placing one count
        # in their fixed target polygon.  The dead-fraction logit must fall
        # strictly at every rung, and the final context must be 128 + 1.
        design = allocation_design(events, "Train")
        eligible_targets = design.target[design.eligible_event]
        n_poly = int(train_poly.sum())
        rungs = (0, 1, len(eligible_targets) // 2, len(eligible_targets))
        controlled = torch.full(
            (len(rungs), n_poly), float(torch.log(torch.tensor(LOG_OFFSET))))
        for row, k in enumerate(rungs):
            controlled[row, eligible_targets[:k]] = float(
                torch.log(torch.tensor(LOG_OFFSET + 1.0)))
        controlled_summary = emb.raw_dead_summary(controlled)
        assert bool((controlled_summary[1:] < controlled_summary[:-1]).all())
        n_train_events = len(design.event_names)
        dummy_event = torch.full(
            (len(rungs), n_train_events),
            float(torch.log(torch.tensor(LOG_OFFSET))))
        emb.set_standardisation(controlled, dummy_event)
        context = emb(controlled, dummy_event)
        assert context.shape == (len(rungs), 129)

        candidates = [e for e in events
                      if e.n_poly and any(len(i) for i in e.poly_cell_idx)]
        event = min(candidates, key=lambda e: e.n_cells)
        base = StudentTSimulator([event], device=device)
        aug = ZeroHurdleStudentTSimulator([event], device=device,
                                          reporting_seed=91)
        prior = ZeroHurdlePrior()
        torch.manual_seed(123)
        theta = prior.sample(3)
        theta[:, PI_Z_INDEX] = 0.0
        o0 = base.simulate(theta[:, :13], subset="All", seed=456)
        o1 = aug.simulate(theta, subset="All", seed=456)
        assert torch.equal(o0["total"], o1["total"])
        assert torch.equal(o0["poly"], o1["poly"])
        assert not bool(aug.poly_empty_mask("All")[
            aug.allocation("All").target].any())
        # A repeated seeded wrapper call is independent of intervening calls.
        r1 = aug.simulate(theta, subset="All", seed=789)
        aug.simulate(theta, subset="All", seed=790)
        r2 = aug.simulate(theta, subset="All", seed=789)
        assert torch.equal(r1["total"], r2["total"])
        assert torch.equal(r1["poly"], r2["poly"])
        result.update({
            "explicit_summary_matches_phase6": True,
            "explicit_summary_observed": float(observed_summary),
            "explicit_summary_monotone_zero_removal": True,
            "explicit_summary_context_dim": context.shape[1],
            "real_event": event.name,
            "pi_zero_exact_student_t_nesting": True,
            "seeded_wrapper_repeatable": True,
            "allocation_is_nonempty": True,
        })
    return result
