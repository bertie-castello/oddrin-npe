"""Amortised Cost Estimation, version 2 (Gao, Deistler & Macke 2023).

`gbi.py` is the version-1 implementation and is left untouched (its checkpoints
and the four published GBI rows depend on it). This module rebuilds the same
idea with four changes, each aimed at a specific documented weakness of the v1
results (PHASE_LOG "Phase 2 fix (iv)" and "Answered: are GBI / RNPE handicapped
by the simulation budget?").

WHAT V1 DID, AND WHAT IT FOUND
------------------------------
v1 regressed a network c_psi(theta, x_o) on unbiased two-draw plug-in labels of
the expected per-event ENERGY SCORE (later also a bounded RBF-MMD), then
sampled pi(theta) exp(-beta c_psi(theta, x_o)) by adaptive RWM. Findings:
  * the amortisation is excellent -- r = 0.983-0.999 vs a 40-simulation Monte
    Carlo cost, so nothing is bottlenecked by the regression;
  * the generalized posterior nonetheless has much worse CRPS than the
    likelihood NPE, because at the coverage-calibrated beta the cost surface is
    SHALLOW, so the posterior is diffuse;
  * a bounded (MMD) kernel buys the best large-event calibration in the whole
    study but the worst CRPS -- a bias<->sharpness frontier, with the loss as
    the dial;
  * more simulations do not help: the bottleneck is the TARGET, not the fit.

THE FOUR CHANGES HERE
---------------------
1. PER-EVENT COST HEAD.  v1 emitted one scalar, the already-weighted sum over
   events, so "plain" and "size-weighted" needed two separate trainings and no
   other weighting was reachable. `PerEventCostNet` emits c_psi(theta, x_o)_e,
   one value per event, from the event-level tokens of the embedding. Any
   weighting -- plain, size-weighted, decision-weighted, or the random Dirichlet
   weights of the MMD posterior bootstrap (`mmdpb.py`) -- is then a dot product
   at inference time, from ONE trained network. It also gives the regression E
   targets instead of 1, which is strictly more supervision per simulation.

2. MULTI-BANDWIDTH KERNEL.  The diagnosis for the MMD variants' poor CRPS was
   saturation: with one median-heuristic bandwidth, every miss larger than the
   bandwidth costs the same, so the surface flattens and the posterior
   over-disperses. A kernel mixture k = (1/L) sum_l exp(-d^2/(2 h_l^2)) with
   h_l = median * (1/8, 1/4, 1/2, 1, 2) stays bounded -- so the robustness
   argument (Cherief-Abdellatif & Alquier; Dellaporta et al.) survives -- but
   the short bandwidths restore curvature near the data, which is exactly the
   information the single-bandwidth cost threw away.

3. J-DRAW U-STATISTIC LABELS.  v1 used the minimal J = 2 draws per theta. The
   label is then unbiased but noisy, and label noise is what limits how much
   fine structure the regression can resolve even when the *mean* fit is
   r = 0.999. With J draws the estimator averages J(J-1)/2 cross terms, cutting
   label variance by roughly J^2/4 at a cost of (J-2) extra simulations per
   theta -- ~25 s per extra draw of a 61k bank on the RTX 4090.

4. HONEST beta SELECTION.  v1 chose beta for nominal coverage, which landed on
   a near-prior beta = 0.01 for the plain energy cost. `select_beta` here can
   optimise held-out predictive CRPS instead (the metric the study reports),
   with coverage kept as a reported diagnostic rather than the objective.

The generalized posterior itself is unchanged in form:
    pi_GBI(theta | x_o) prop_to pi(theta) exp(-beta * sum_e w_e c_psi(theta,x_o)_e).
"""
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CACHE_DIR, LAPLACE_SCALE, LOG_OFFSET, UNIFORM_BOUNDS
from .embedding import mlp
from .flows import ParamTransform
from .gbi import _seg_max, _seg_sum, event_weights  # noqa: F401  (re-exported)
from .priors import Prior
from .simulator import MortalitySimulator
from .summaries import all_event_features, all_polygon_features

DRAW_DIR = CACHE_DIR / "simbank_draws"
CHUNK = 512
DRAW_CACHE_SCHEMA = 2
DRAW_CACHE_NAME = "ace-extra-draws-with-event-totals"

# bandwidth ladder multiplying the per-event median heuristic
BW_SCALES = (0.125, 0.25, 0.5, 1.0, 2.0)


def _device():
    from .config import resolve_train_device
    return resolve_train_device()


# ---------------------------------------------------------------------------
# Extra simulator draws (J > 2).  Draws 1 and 2 already live in cache/simbank
# and cache/simbank_pair; this adds draws 3..J in cache/simbank_draws.
# ---------------------------------------------------------------------------

def build_draw_bank(events, bank_theta, n_extra, batch=256, seed0=310000,
                    sim=None, verbose=True, draw_dir=None,
                    require_total=False):
    """Simulate `n_extra` FURTHER independent draws for each bank theta.

    Stored chunk-aligned as ``poly`` (n, n_extra, P) and the matched ``total``
    (n, n_extra, E) in cache/simbank_draws.  Schema-v1 chunks contained only
    polygons; they remain usable by the historical polygon-only target, but a
    joint polygon/total request fails closed rather than silently mismatching
    or omitting its event-total component.
    Resumable in the chunk dimension; changing n_extra invalidates the cache
    (the file records it and a mismatch raises).
    """
    draw_dir = Path(draw_dir) if draw_dir is not None else DRAW_DIR
    draw_dir.mkdir(exist_ok=True)
    sim = sim if sim is not None else MortalitySimulator(events)
    from .gbi import _simulator_manifest
    sim_manifest = _simulator_manifest(sim, events)
    n = bank_theta.shape[0]
    files = sorted(draw_dir.glob("chunk_*.pt"))
    if files:
        head = torch.load(files[0], weights_only=True)
        if head["poly"].shape[1] != n_extra:
            raise ValueError(
                f"cache/simbank_draws holds {head['poly'].shape[1]} extra draws "
                f"but {n_extra} were requested -- delete the directory to rebuild")
    for k0, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        if require_total and (c.get("schema_version") != DRAW_CACHE_SCHEMA
                              or c.get("schema_name") != DRAW_CACHE_NAME
                              or "total" not in c):
            raise ValueError(
                f"{f} is an old/incompatible polygon-only ACE draw cache; "
                "joint event-total CRPS requires a fresh versioned draw_dir")
        if "total" in c and (c["total"].shape[:2] != c["poly"].shape[:2]):
            raise ValueError(f"{f} has unmatched polygon/total draw axes")
        lo0 = k0 * CHUNK
        hi0 = min(lo0 + len(c["poly"]), n)
        from .gbi import _theta_sha256
        if c.get("theta_sha256") != _theta_sha256(bank_theta[lo0:hi0]):
            raise ValueError(f"{f} does not match the requested theta bank; "
                             "use a fresh variant-specific draw_dir")
        if c.get("simulator_manifest") != sim_manifest:
            raise ValueError(f"{f} simulator manifest mismatch; use a fresh "
                             "variant/config-specific draw_dir")
    k = len(files)
    have = sum(len(torch.load(f, weights_only=True)["poly"]) for f in files)
    while have < n:
        t0 = time.time()
        lo, hi = k * CHUNK, min((k + 1) * CHUNK, n)
        th = bank_theta[lo:hi]
        per_draw, per_draw_total = [], []
        for d in range(n_extra):
            polys, totals = [], []
            for j in range(0, th.shape[0], batch):
                out = sim.simulate(
                    th[j:j + batch], subset="All",
                    seed=seed0 + k * 1000 + d * 100 + j)
                polys.append(out["poly"])
                totals.append(out["total"])
            per_draw.append(torch.cat(polys))
            per_draw_total.append(torch.cat(totals))
        from .gbi import _theta_sha256
        chunk = {"schema_name": DRAW_CACHE_NAME,
                 "schema_version": DRAW_CACHE_SCHEMA,
                 "poly": torch.stack(per_draw, dim=1),
                 "total": torch.stack(per_draw_total, dim=1),
                 "theta_sha256": _theta_sha256(th),
                 "simulator": type(sim).__name__, "seed0": int(seed0),
                 "event_ids": [int(e.event_id) for e in events],
                 "simulator_manifest": sim_manifest}
        tmp = draw_dir / f"chunk_{k:04d}.pt.tmp"
        torch.save(chunk, tmp)
        tmp.rename(draw_dir / f"chunk_{k:04d}.pt")
        have = hi
        k += 1
        if verbose:
            rate = (hi - lo) * n_extra / (time.time() - t0)
            print(f"draw bank: {have}/{n} ({rate:.1f} sims/s, "
                  f"eta {(n - have) * n_extra / rate / 60:.0f} min)", flush=True)
    return have


def load_draw_bank(n=None, draw_dir=None, bank_theta=None,
                   require_total=False):
    """Load cached extra draws.

    The default return remains the historical polygon tensor.  With
    ``require_total=True`` the cache must be current and the return is a dict
    containing matched ``poly`` and ``total`` tensors.
    """
    draw_dir = Path(draw_dir) if draw_dir is not None else DRAW_DIR
    files = sorted(draw_dir.glob("chunk_*.pt"))
    chunks = []
    from .gbi import _theta_sha256
    for k, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        if require_total and (c.get("schema_version") != DRAW_CACHE_SCHEMA
                              or c.get("schema_name") != DRAW_CACHE_NAME
                              or "total" not in c):
            raise ValueError(
                f"{f} is an old/incompatible polygon-only ACE draw cache; "
                "joint event-total CRPS requires a fresh versioned draw_dir")
        if "total" in c and c["total"].shape[:2] != c["poly"].shape[:2]:
            raise ValueError(f"{f} has unmatched polygon/total draw axes")
        if bank_theta is not None:
            lo, hi = k * CHUNK, min((k + 1) * CHUNK, len(bank_theta))
            if c.get("theta_sha256") != _theta_sha256(bank_theta[lo:hi]):
                raise ValueError(f"theta fingerprint mismatch in {f}")
        chunks.append(c)
    if not files:
        return None
    poly = torch.cat([c["poly"] for c in chunks])
    if n is not None:
        poly = poly[:n]
    if not require_total:
        return poly
    total = torch.cat([c["total"] for c in chunks])
    if n is not None:
        total = total[:n]
    return {"poly": poly, "total": total}


# ---------------------------------------------------------------------------
# Per-event scoring-rule labels from J draws.
# ---------------------------------------------------------------------------

def per_event_sqdist(x, y, ev_idx, n_ev):
    """Per-event squared Euclidean distance, (B, n_ev)."""
    return _seg_sum((x - y) ** 2, ev_idx, n_ev)


def multi_rbf(d2, h2):
    """Bounded kernel mixture. d2 (B, n_ev); h2 (n_ev, L) -> (B, n_ev)."""
    return torch.exp(-d2[:, :, None] / (2 * h2[None, :, :])).mean(dim=2)


def _per_event_marginal_crps(draws, xo, ev_idx, n_ev):
    """Mean univariate ensemble CRPS within each event.

    Averaging (rather than summing) over an event's polygons prevents the few
    many-polygon events from dominating the generalized posterior.  The
    U-statistic form is unbiased for the population CRPS.
    """
    _, J, _ = draws.shape
    count = _seg_sum(torch.ones_like(xo), ev_idx, n_ev).clamp_min(1.0)
    cross = torch.stack([
        _seg_sum((draws[:, j] - xo).abs(), ev_idx, n_ev)
        for j in range(J)
    ]).mean(0)
    within, npair = 0.0, 0
    for i in range(J):
        for j in range(i + 1, J):
            within = within + _seg_sum(
                (draws[:, i] - draws[:, j]).abs(), ev_idx, n_ev)
            npair += 1
    return (cross - 0.5 * within / npair) / count


def _ensemble_marginal_crps(draws, xo):
    """Unbiased marginal ensemble CRPS for already aligned dimensions.

    ``draws`` is (B, J, D), ``xo`` is (B, D), and the result is (B, D).
    This is used for the one event-total coordinate belonging to each event.
    """
    if draws.ndim != 3 or xo.ndim != 2:
        raise ValueError("total draws/observations must have shapes (B,J,E)/(B,E)")
    B, J, D = draws.shape
    if xo.shape != (B, D):
        raise ValueError(
            f"unmatched total shapes: draws {tuple(draws.shape)}, xo {tuple(xo.shape)}")
    cross = (draws - xo[:, None, :]).abs().mean(dim=1)
    within, npair = 0.0, 0
    for i in range(J):
        for j in range(i + 1, J):
            within = within + (draws[:, i] - draws[:, j]).abs()
            npair += 1
    return cross - 0.5 * within / npair


def per_event_labels(draws, xo, ev_idx, n_ev, kind="mmd", h2=None,
                     tail_lambda=0.0, tail_threshold_count=100.0,
                     total_draws=None, total_o=None, total_lambda=0.0):
    """Unbiased per-event scoring-rule labels from J simulator draws.

    draws: (B, J, P) log(y+10) simulations for ONE theta each; xo: (B, P) target.
    kind='energy' -> energy score  E||X-y|| - 1/2 E||X-X'||
    kind='mmd'    -> kernel score  E k(X,X') - 2 E k(X,y)   (= MMD^2 - k(y,y))
    kind='crps'   -> mean polygon marginal CRPS within each event, optionally
                     plus ``total_lambda`` times the event-total CRPS.  The
                     ``tail_lambda`` term applies the same proper transformed
                     twCRPS to both components, with
                     v(z)=max(z-log(threshold+10),0).
    All are proper; energy/MMD reduce to gbi.py's two-draw form at J = 2.
    Returns (B, n_ev); LOWER is better.
    """
    B, J, _ = draws.shape
    assert J >= 2, "need at least two draws for an unbiased label"
    if kind == "crps":
        ordinary = _per_event_marginal_crps(draws, xo, ev_idx, n_ev)
        total_lambda = float(total_lambda)
        if total_lambda < 0:
            raise ValueError("total_lambda must be non-negative for a proper score")
        if total_lambda:
            if total_draws is None or total_o is None:
                raise ValueError(
                    "total_lambda > 0 requires matched total_draws and total_o")
            if (total_draws.ndim != 3
                    or tuple(total_draws.shape) != (B, J, n_ev)):
                raise ValueError(
                    f"total_draws must have shape ({B},{J},{n_ev}); got "
                    f"{tuple(total_draws.shape)}")
            ordinary = ordinary + total_lambda * _ensemble_marginal_crps(
                total_draws, total_o)
        if tail_lambda == 0:
            return ordinary
        u = math.log(float(tail_threshold_count) + LOG_OFFSET)
        vdraws = torch.relu(draws - u)
        vxo = torch.relu(xo - u)
        tail = _per_event_marginal_crps(vdraws, vxo, ev_idx, n_ev)
        if total_lambda:
            tail = tail + total_lambda * _ensemble_marginal_crps(
                torch.relu(total_draws - u), torch.relu(total_o - u))
        return ordinary + float(tail_lambda) * tail
    if kind == "energy":
        cross = torch.stack(
            [torch.sqrt(per_event_sqdist(draws[:, j], xo, ev_idx, n_ev) + 1e-12)
             for j in range(J)]).mean(0)
        within, npair = 0.0, 0
        for i in range(J):
            for j in range(i + 1, J):
                within = within + torch.sqrt(
                    per_event_sqdist(draws[:, i], draws[:, j], ev_idx, n_ev) + 1e-12)
                npair += 1
        return cross - 0.5 * within / npair
    if h2 is None:
        raise ValueError("kind='mmd' needs squared bandwidths h2 (n_ev, L)")
    cross = torch.stack(
        [multi_rbf(per_event_sqdist(draws[:, j], xo, ev_idx, n_ev), h2)
         for j in range(J)]).mean(0)
    within, npair = 0.0, 0
    for i in range(J):
        for j in range(i + 1, J):
            within = within + multi_rbf(
                per_event_sqdist(draws[:, i], draws[:, j], ev_idx, n_ev), h2)
            npair += 1
    return within / npair - 2.0 * cross


def median_bandwidths(x1_tr, ev_idx, n_ev, n_pairs=4096, seed=0,
                      scales=BW_SCALES):
    """Per-event bandwidth LADDER: the median-heuristic distance times
    `scales`. Returns h (n_ev, L). The single-bandwidth v1 heuristic is the
    scales=(1.0,) special case."""
    torch.manual_seed(seed)
    N = x1_tr.shape[0]
    i = torch.randint(0, N, (n_pairs,))
    j = torch.randint(0, N, (n_pairs,))
    d = torch.sqrt(per_event_sqdist(x1_tr[i], x1_tr[j], ev_idx, n_ev) + 1e-12)
    med = d.median(dim=0).values.clamp_min(0.1)
    return med[:, None] * torch.tensor(scales, dtype=med.dtype)[None, :]


# ---------------------------------------------------------------------------
# Embedding that keeps the per-event tokens.
# ---------------------------------------------------------------------------

class EventTokenEmbedding(nn.Module):
    """Same hierarchy as HierarchicalEmbedding (polygon MLP -> pool per event
    -> event MLP), but returns the (B, E, d_event) EVENT TOKENS alongside the
    globally pooled context. The tokens are what makes a per-event cost head
    possible; the pooled vector is still passed to the head so each event's
    cost can depend on the whole observation (that is the amortisation).

    Deliberately a separate class: HierarchicalEmbedding's parameter names are
    baked into every saved checkpoint in cache/.
    """

    def __init__(self, events, subset="Train", d_poly=48, d_event=64,
                 d_out=128, hidden=96):
        super().__init__()
        keep = [e for e in events if subset == "All" or e.flag == subset]
        self.n_events = len(keep)

        poly_feat = all_polygon_features(events, subset)
        event_feat = all_event_features(events, subset)
        poly_event, keep_poly = [], []
        for k, e in enumerate(keep):
            poly_event.append(torch.full((e.n_poly,), k, dtype=torch.long))
            keep_poly.append(~e.poly_empty)
        poly_event = torch.cat(poly_event)
        keep_poly = torch.cat(keep_poly)

        self.register_buffer("poly_feat", poly_feat[keep_poly])
        self.register_buffer("poly_event", poly_event[keep_poly])
        self.register_buffer("keep_poly", keep_poly)
        self.register_buffer("event_feat", event_feat)
        counts = torch.bincount(self.poly_event, minlength=self.n_events)
        self.register_buffer("poly_counts", counts.clamp_min(1).float())

        n_keep = int(keep_poly.sum())
        self.register_buffer("poly_x_mean", torch.zeros(n_keep))
        self.register_buffer("poly_x_std", torch.ones(n_keep))
        self.register_buffer("event_x_mean", torch.zeros(self.n_events))
        self.register_buffer("event_x_std", torch.ones(self.n_events))
        self.register_buffer("poly_feat_mean", poly_feat[keep_poly].mean(0))
        self.register_buffer("poly_feat_std",
                             poly_feat[keep_poly].std(0).clamp_min(1e-6))
        self.register_buffer("event_feat_mean", event_feat.mean(0))
        self.register_buffer("event_feat_std",
                             event_feat.std(0).clamp_min(1e-6))

        self.poly_net = mlp(1 + poly_feat.shape[1], d_poly, hidden)
        self.event_net = mlp(2 * d_poly + 1 + event_feat.shape[1], d_event, hidden)
        self.out_net = mlp(2 * d_event, d_out, hidden)
        self.d_event = d_event
        self.d_out = d_out

    def set_standardisation(self, poly_x, event_x):
        px = poly_x[:, self.keep_poly]
        self.poly_x_mean.copy_(px.mean(0))
        self.poly_x_std.copy_(px.std(0).clamp_min(1e-6))
        self.event_x_mean.copy_(event_x.mean(0))
        self.event_x_std.copy_(event_x.std(0).clamp_min(1e-6))

    def forward(self, poly_x, event_x):
        """-> (tokens (B, E, d_event), pooled (B, d_out))."""
        B = event_x.shape[0]
        ex = ((event_x - self.event_x_mean) / self.event_x_std).unsqueeze(-1)
        px = (poly_x[:, self.keep_poly] - self.poly_x_mean) / self.poly_x_std
        pf = (self.poly_feat - self.poly_feat_mean) / self.poly_feat_std
        h = self.poly_net(torch.cat(
            [px.unsqueeze(-1), pf.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        d = h.shape[-1]
        idx = self.poly_event[None, :, None].expand(B, -1, d)
        mean_pool = torch.zeros(B, self.n_events, d, device=h.device, dtype=h.dtype)
        mean_pool.scatter_add_(1, idx, h)
        mean_pool = mean_pool / self.poly_counts[None, :, None]
        max_pool = torch.full((B, self.n_events, d), -1e9, device=h.device,
                              dtype=h.dtype)
        max_pool.scatter_reduce_(1, idx, h, reduce="amax", include_self=True)
        ef = (self.event_feat - self.event_feat_mean) / self.event_feat_std
        tokens = self.event_net(torch.cat(
            [mean_pool, max_pool, ex, ef.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        pooled = self.out_net(torch.cat(
            [tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1))
        return tokens, pooled


# ---------------------------------------------------------------------------
# Per-event amortised cost network.
# ---------------------------------------------------------------------------

class PerEventCostNet(nn.Module):
    """c_psi(theta, x_o) -> (B, n_events), one expected scoring-rule cost per
    event, amortised over both theta and the observation."""

    def __init__(self, events, subset="Train", d_ctx=128, d_theta=64,
                 hidden=128, dim=12, transform: ParamTransform | None = None):
        super().__init__()
        self.embedding = EventTokenEmbedding(events, subset=subset, d_out=d_ctx)
        self.transform = transform or ParamTransform(dim, UNIFORM_BOUNDS)
        self.theta_net = mlp(dim, d_theta, hidden)
        self.head = mlp(d_theta + self.embedding.d_event + d_ctx, 1, hidden)
        self.dim = dim
        self.n_events = self.embedding.n_events
        self.register_buffer("z_mean", torch.zeros(dim))
        self.register_buffer("z_std", torch.ones(dim))
        self.register_buffer("label_mean", torch.zeros(self.n_events))
        self.register_buffer("label_std", torch.ones(self.n_events))

    def set_theta_standardisation(self, theta):
        z, _ = self.transform.forward(theta)
        self.z_mean.copy_(z.mean(0))
        self.z_std.copy_(z.std(0).clamp_min(1e-6))

    def set_label_standardisation(self, labels):
        """labels (N, n_events) -- per-event location/scale, because events
        differ by an order of magnitude in polygon count and hence in cost."""
        self.label_mean.copy_(labels.mean(0))
        self.label_std.copy_(labels.std(0).clamp_min(1e-6))

    def _head(self, theta, tokens, pooled):
        z, _ = self.transform.forward(theta)
        z = (z - self.z_mean) / self.z_std
        te = self.theta_net(z)                                   # (B, d_theta)
        if tokens.ndim == 2:                                     # single ctx
            tokens = tokens[None].expand(theta.shape[0], -1, -1)
        if pooled.ndim == 1:
            pooled = pooled[None].expand(theta.shape[0], -1)
        E = tokens.shape[1]
        h = torch.cat([te[:, None, :].expand(-1, E, -1), tokens,
                       pooled[:, None, :].expand(-1, E, -1)], dim=-1)
        out = self.head(h).squeeze(-1)                            # (B, E)
        return out * self.label_std + self.label_mean

    def forward(self, theta, poly_x, event_x):
        tokens, pooled = self.embedding(poly_x, event_x)
        return self._head(theta, tokens, pooled)

    @torch.no_grad()
    def context(self, poly_x_o, event_x_o):
        tokens, pooled = self.embedding(poly_x_o, event_x_o)
        return tokens[0], pooled[0]

    def cost_given_ctx(self, theta, ctx):
        """ctx = (tokens (E, d_event), pooled (d_out,)) -> (B, E)."""
        return self._head(theta, ctx[0], ctx[1])

    def total_cost(self, theta, ctx, weights=None):
        """Weighted sum over events -> (B,). `weights` (E,) or (B, E)."""
        c = self.cost_given_ctx(theta, ctx)
        if weights is None:
            return c.sum(dim=1)
        if weights.ndim == 1:
            return (c * weights[None, :]).sum(dim=1)
        return (c * weights).sum(dim=1)


def train_cost_net(net: PerEventCostNet, theta, draws_tr, x1_tr, total1_tr,
                   ev_idx, n_ev, *, kind="mmd", h2=None, val_frac=0.1,
                   batch=512, lr=5e-4, max_epochs=200, patience=15, seed=0,
                   verbose=True, log_every=5, tail_lambda=0.0,
                   tail_threshold_count=100.0, total_draws_tr=None,
                   total_lambda=0.0):
    """Regress per-event costs on per-event scoring-rule labels.

    theta      (N, dim)
    draws_tr   (N, J, P_train)  J simulator draws per theta, train-event columns
    x1_tr      (N, P_train)     draw 1 again, used as the prior-predictive
                                TARGET pool (shuffled -> amortisation over x_o)
    total1_tr  (N, E_train)     matching event totals for the embedding
    total_draws_tr (N, J, E_train), required only when total_lambda > 0
    Large arrays stay on CPU; minibatches move to the device.
    """
    torch.manual_seed(seed)
    total_lambda = float(total_lambda)
    if total_lambda < 0:
        raise ValueError("total_lambda must be non-negative")
    if total_lambda and total_draws_tr is None:
        raise ValueError("total_lambda > 0 requires total_draws_tr")
    dev = _device()
    n = theta.shape[0]
    perm = torch.randperm(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Fit every preprocessing statistic on the training partition only; the
    # validation bank must remain genuinely held out for early stopping.
    net.set_theta_standardisation(theta[tr_idx])
    net.embedding.set_standardisation(x1_tr[tr_idx], total1_tr[tr_idx])
    j0 = tr_idx[torch.randperm(len(tr_idx))[:4096]]
    i0 = tr_idx[torch.randperm(len(tr_idx))[:4096]]
    joint = ({"total_draws": total_draws_tr[i0],
              "total_o": total1_tr[j0], "total_lambda": total_lambda}
             if total_lambda else {})
    net.set_label_standardisation(
        per_event_labels(draws_tr[i0], x1_tr[j0], ev_idx, n_ev, kind, h2,
                         tail_lambda, tail_threshold_count, **joint))

    net.to(dev)
    theta_d = theta.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}

    def batch_loss(bi, bj):
        joint = ({"total_draws": total_draws_tr[bi],
                  "total_o": total1_tr[bj], "total_lambda": total_lambda}
                 if total_lambda else {})
        lab = per_event_labels(draws_tr[bi], x1_tr[bj], ev_idx, n_ev,
                               kind, h2, tail_lambda,
                               tail_threshold_count, **joint).to(dev)
        pred = net(theta_d[bi.to(dev)], x1_tr[bj].to(dev), total1_tr[bj].to(dev))
        # standardised MSE: without this the few large-polygon events dominate
        return F.mse_loss((pred - net.label_mean) / net.label_std,
                          (lab - net.label_mean) / net.label_std)

    for epoch in range(max_epochs):
        net.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        jdx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            bi, bj = idx[k:k + batch], jdx[k:k + batch]
            m = min(len(bi), len(bj))
            bi, bj = bi[:m], bj[:m]
            loss = batch_loss(bi, bj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * m
            nb += m
        train_loss = tot / max(nb, 1)

        net.eval()
        with torch.no_grad():
            vj = val_idx[torch.randperm(len(val_idx))]
            vl, nv = 0.0, 0
            for k in range(0, len(val_idx), 2048):
                bi, bj = val_idx[k:k + 2048], vj[k:k + 2048]
                m = min(len(bi), len(bj))
                if m == 0:
                    continue
                vl += batch_loss(bi[:m], bj[:m]).item() * m
                nv += m
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        if val_loss < best - 1e-6:
            best, bad, best_state = val_loss, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"ace epoch {epoch:3d}  train {train_loss:.5f}  "
                  f"val {val_loss:.5f} (best {best:.5f}, bad {bad}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.cpu().eval()
    hist["best_val"] = best
    return hist


def save_cost_net(net: PerEventCostNet, name: str, meta=None):
    tr = net.transform
    bounds = {int(i): (tr.lo[i].item(), tr.hi[i].item())
              for i in torch.where(tr.is_unif)[0]}
    torch.save({"state": net.state_dict(), "dim": net.dim, "bounds": bounds,
                "d_ctx": net.embedding.d_out, "meta": meta or {}},
               CACHE_DIR / f"{name}.pt")


def load_cost_net(events, name: str, subset="Train"):
    ckpt = torch.load(CACHE_DIR / f"{name}.pt", weights_only=False)
    tr = ParamTransform(ckpt["dim"], ckpt["bounds"])
    net = PerEventCostNet(events, subset=subset, dim=ckpt["dim"],
                          d_ctx=ckpt["d_ctx"], transform=tr)
    net.load_state_dict(ckpt["state"])
    net.eval()
    return net, ckpt["meta"]


# ---------------------------------------------------------------------------
# Generalized posterior with arbitrary per-event weights.
# ---------------------------------------------------------------------------

class GBIPosterior:
    """pi(theta) exp(-beta * sum_e w_e c_psi(theta, x_o)_e), adaptive RWM in the
    unconstrained space (so the box prior is respected exactly)."""

    def __init__(self, net: PerEventCostNet, transform: ParamTransform,
                 prior=None, device=None):
        from .config import resolve_train_device
        self.device = resolve_train_device(device)
        self.net = net.to(self.device).eval()
        self.tr = transform
        self.prior = prior or Prior()

    def theta_and_logprior(self, z):
        is_unif = self.tr.is_unif.to(z.device)
        lo, hi = self.tr.lo.to(z.device), self.tr.hi.to(z.device)
        u = torch.sigmoid(z)
        theta = torch.where(is_unif, lo + u * (hi - lo), z)
        logvol = torch.where(
            is_unif, torch.log(hi - lo) + F.logsigmoid(z) + F.logsigmoid(-z),
            torch.zeros_like(z))
        lap = -torch.abs(z) / LAPLACE_SCALE - math.log(2 * LAPLACE_SCALE)
        logprior = torch.where(~is_unif, lap, torch.zeros_like(z))
        return theta, (logvol + logprior).sum(1)

    @torch.no_grad()
    def log_target(self, z, ctx, beta, weights):
        theta, lp = self.theta_and_logprior(z)
        return lp - beta * self.net.total_cost(theta, ctx, weights)

    @torch.no_grad()
    def context(self, poly_x, event_x):
        """Embed an observation on the sampler device."""
        return self.net.context(poly_x.to(self.device), event_x.to(self.device))

    @torch.no_grad()
    def sample(self, ctx, beta, weights=None, n_chains=200, n_iter=6000,
               burn=2000, thin=5, seed=0, verbose=False, *, n_samples=None,
               return_diagnostics=False, initial_theta=None):
        """Draw from the generalized posterior with adaptive random-walk MH.

        The historical/default return remains one flat ``(N, dim)`` tensor in
        retained-iteration-major order.  Two opt-in arguments support honest
        downstream convergence gates without changing existing callers:

        ``n_samples``
            Request an exact number of flat draws.  The sampler runs enough
            retained iterations to give every chain the same number of draws,
            then trims only the flat return.  The balanced, possibly slightly
            larger chain array is retained for valid R-hat/ESS diagnostics.
        ``return_diagnostics``
            Return a dict containing ``samples``, ``chains`` with shape
            ``(n_chains, draws_per_chain, dim)``, post-warmup acceptance,
            split-R-hat, ESS, and explicit requested/generated/returned counts.
        ``initial_theta``
            Optional supported theta rows used to initialise the chains.  Pass
            exactly ``n_chains`` rows, or a larger pool which is deterministically
            subsampled at evenly spaced indices.  The default remains iid prior
            initialisation and therefore preserves historical sampling behavior.

        R-hat and ESS are evaluated on the balanced chain array in theta space.
        They are diagnostics, not automatic acceptance criteria; production
        scripts should set thresholds appropriate to their use of the draws.
        """
        if n_chains < 1:
            raise ValueError("n_chains must be positive")
        if burn < 0:
            raise ValueError("burn must be non-negative")
        if thin < 1:
            raise ValueError("thin must be positive")
        requested = None
        if n_samples is not None:
            requested = int(n_samples)
            if requested < 1:
                raise ValueError("n_samples must be positive")
            draws_per_chain = math.ceil(requested / n_chains)
            # Retention includes iteration `burn`, hence the +1 rather than a
            # full final thinning interval.  This fixes the old callers' easy
            # mistake of generating roughly twice the requested sample count.
            n_iter = burn + (draws_per_chain - 1) * thin + 1
        if n_iter <= burn:
            raise ValueError("n_iter must exceed burn so at least one draw is retained")

        torch.manual_seed(seed)
        ctx = tuple(v.to(self.device) for v in ctx)
        if weights is not None:
            weights = weights.to(self.device)
        init_info = {"source": "prior", "pool_rows": int(n_chains),
                     "selected_indices": None}
        if initial_theta is None:
            theta0 = self.prior.sample(n_chains)[:, :self.tr.dim]
        else:
            pool = torch.as_tensor(initial_theta).detach()
            if pool.ndim != 2 or pool.shape[1] != self.tr.dim:
                raise ValueError(
                    f"initial_theta must have shape (N,{self.tr.dim}); got "
                    f"{tuple(pool.shape)}")
            if pool.shape[0] < n_chains:
                raise ValueError(
                    f"initial_theta has {pool.shape[0]} rows for {n_chains} chains")
            if not torch.isfinite(pool).all():
                raise ValueError("initial_theta contains non-finite values")
            is_unif = self.tr.is_unif.to(pool.device)
            lo, hi = self.tr.lo.to(pool.device), self.tr.hi.to(pool.device)
            outside = ((pool[:, is_unif] < lo[is_unif])
                       | (pool[:, is_unif] > hi[is_unif]))
            if outside.any():
                raise ValueError(
                    "initial_theta contains values outside the bounded prior support")
            if pool.shape[0] == n_chains:
                selected = torch.arange(n_chains)
            else:
                selected = torch.linspace(
                    0, pool.shape[0] - 1, n_chains).round().long()
            theta0 = pool[selected]
            init_info = {"source": "initial_theta",
                         "pool_rows": int(pool.shape[0]),
                         "selected_indices": selected.tolist()}
        theta0 = theta0.to(self.device, dtype=next(self.net.parameters()).dtype)
        z, _ = self.tr.forward(theta0)
        step = 0.4
        prop_sd = torch.ones(self.tr.dim, device=self.device)
        logp = self.log_target(z, ctx, beta, weights)
        samples = []
        acc = torch.zeros((), dtype=torch.long, device=self.device)
        tried = 0
        # Keep counters on the engine device: copying the accept mask to CPU on
        # every iteration would serialize an otherwise batched CUDA sampler.
        post_accept = torch.zeros(n_chains, device=self.device)
        post_trials = 0
        for it in range(n_iter):
            zp = z + step * prop_sd * torch.randn_like(z)
            lpp = self.log_target(zp, ctx, beta, weights)
            a = torch.log(torch.rand(z.shape[0], device=z.device)) < (lpp - logp)
            z = torch.where(a[:, None], zp, z)
            logp = torch.where(a, lpp, logp)
            if it < burn:
                acc += a.sum()
                tried += z.shape[0]
            if it >= burn:
                post_accept += a
                post_trials += 1
            if it < burn and (it + 1) % 100 == 0:
                step *= math.exp(0.6 * (float(acc) / tried - 0.234))
                prop_sd = z.std(0).clamp_min(1e-3)
                acc.zero_()
                tried = 0
            if it >= burn and (it - burn) % thin == 0:
                samples.append(self.theta_and_logprior(z)[0].clone())
            if verbose and it % 1000 == 0:
                print(f"  ace mcmc it {it}: logp {logp.mean():.1f}, "
                      f"step {step:.3f}", flush=True)

        # stack as (retained iterations, chains, dim): reshaping this preserves
        # the exact ordering returned by the historical torch.cat(samples).
        by_iteration = torch.stack(samples, dim=0).cpu()
        chains = by_iteration.permute(1, 0, 2).contiguous()
        flat_all = by_iteration.reshape(-1, self.tr.dim)
        flat = flat_all if requested is None else flat_all[:requested]
        if not return_diagnostics:
            return flat

        # Imported lazily: default ACE sampling has no dependency on the RNPE
        # machinery, while the diagnostic path reuses its separately tested
        # conventional implementations.
        from .rnpe import ess, split_rhat
        rhat = split_rhat(chains)
        effective = ess(chains)
        acceptance_by_chain = (post_accept.cpu().to(torch.float64)
                               / max(post_trials, 1))
        return {
            "samples": flat,
            "chains": chains,
            "acceptance_by_chain": acceptance_by_chain,
            "acceptance": acceptance_by_chain.mean(),
            "rhat": rhat,
            "ess": effective,
            "requested_draws": requested,
            "actual_draws": int(flat.shape[0]),
            "diagnostic_draws": int(chains.shape[0] * chains.shape[1]),
            "n_chains": int(chains.shape[0]),
            "draws_per_chain": int(chains.shape[1]),
            "post_warmup_proposals_per_chain": int(post_trials),
            "burn": int(burn),
            "thin": int(thin),
            "n_iter": int(n_iter),
            "final_step_size": float(step),
            "device": str(self.device),
            "initialization": init_info,
        }
