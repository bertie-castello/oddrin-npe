"""Generalized Bayesian Inference via amortised cost estimation.

This is CLAUDE.md Phase-2 fix (iv) -- the one branch of the plan never tried by
the model-side / denoising ablations. Instead of the likelihood-based posterior
q(theta|x), we target the *generalized* posterior

    pi_GBI(theta | x_o) prop_to  pi(theta) * exp(-beta * C(theta, x_o))

with an expected-cost (scoring-rule) discrepancy

    C(theta, x_o) = E_{x ~ P_theta}[ ell(x, x_o) ] .

We use the ENERGY SCORE per event on log(y+10):
    ES_e(theta, x_o) = E||x_e - x_{o,e}|| - 1/2 E||x_e - x'_e||   (Euclidean, alpha=1)
which is exactly the discrepancy the thesis's ABC-SMC minimises. The plain cost
sums ES_e over train events; a size-weighted variant upweights large-observed
events to counter the "bulk veto" (the many small events that vetoed every
model-side fix).

AMORTISATION (Gao et al. 2023, "Generalized Bayesian Inference for scientific
simulators via amortized cost estimation"): with two independent simulator
draws x_i, x'_i per theta_i, the plug-in

    hat_ell(theta_i, x_o) = 1/2(||x_i - x_o|| + ||x'_i - x_o||) - 1/2 ||x_i - x'_i||

is an UNBIASED estimate of ES_e(theta_i, x_o) for any target x_o. Regressing a
network c_psi(theta, x_o) on these labels (targets x_o drawn from the prior
predictive) yields E[hat_ell | theta, x_o] = C(theta, x_o) -- the cost surface
for ANY observation, at zero further simulation cost. MCMC over the 12 params
against c_psi then gives the generalized posterior in minutes.
"""
import hashlib
import inspect
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import CACHE_DIR, LAPLACE_SCALE, LOG_OFFSET, UNIFORM_BOUNDS
from ..core.embedding import HierarchicalEmbedding, mlp
from ..core.flows import ParamTransform
from ..core.priors import Prior
from ..simulation.mortality import MortalitySimulator

PAIR_DIR = CACHE_DIR / "simbank_pair"
CHUNK = 512

# size-weighting: weight_e = W_FLOOR + relu(maxlog_e - log(SIZE_THRESH + OFFSET))
W_FLOOR = 0.2
SIZE_THRESH = 50.0


def _device():
    """CUDA > MPS > CPU (override with ODDRIN_TRAIN_DEVICE)."""
    from ..core.config import resolve_train_device
    return resolve_train_device()


# ---------------------------------------------------------------------------
# Second-draw ("pair") bank -- one extra simulation per existing bank theta.
# ---------------------------------------------------------------------------

def _theta_sha256(theta):
    a = theta.detach().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


def _simulator_manifest(sim, events):
    """Stable provenance for cached repeated simulator draws.

    Class name alone is insufficient: range, corruption switches, aggregation
    rules, dtype, or simulator source can change while the class name and bank
    length remain the same.  Only small scalar public configuration values are
    serialized; the source hash covers implementation changes.
    """
    config = {}
    for key in ("rho", "use_legacy_interaction", "apply_mmi_threshold",
                "rule", "rest_effect", "corrupt_total"):
        if hasattr(sim, key):
            value = getattr(sim, key)
            if isinstance(value, (bool, int, float, str)) or value is None:
                config[key] = value
    source = hashlib.sha256()
    seen = set()
    for cls in type(sim).mro():
        if cls is object:
            continue
        try:
            path = Path(inspect.getfile(cls)).resolve()
        except (TypeError, OSError):
            continue
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        source.update(path.read_bytes())
    return {
        "schema": 1,
        "simulator": f"{type(sim).__module__}.{type(sim).__qualname__}",
        "config": config,
        "dtype": str(getattr(sim, "dtype", "unknown")),
        "device": str(getattr(sim, "device", "unknown")),
        "event_ids": [int(e.event_id) for e in events],
        "source_sha256": source.hexdigest(),
    }


def build_pair_bank(events, bank_theta, batch=64, seed0=90000, verbose=True,
                    sim=None, pair_dir=None):
    """Simulate a SECOND independent draw for each theta already in the main
    bank, cached chunk-aligned. Every chunk fingerprints the theta slice and
    simulator configuration; a stale same-length cache fails closed."""
    pair_dir = Path(pair_dir) if pair_dir is not None else PAIR_DIR
    pair_dir.mkdir(exist_ok=True)
    sim = sim if sim is not None else MortalitySimulator(events)
    sim_manifest = _simulator_manifest(sim, events)
    n = bank_theta.shape[0]
    files = sorted(pair_dir.glob("chunk_*.pt"))
    for k0, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        lo0 = k0 * CHUNK
        hi0 = min(lo0 + len(c["poly2"]), n)
        want = _theta_sha256(bank_theta[lo0:hi0])
        if c.get("theta_sha256") != want:
            raise ValueError(f"{f} does not match the requested theta bank; "
                             "use a fresh variant-specific pair_dir")
        if c.get("simulator_manifest") != sim_manifest:
            raise ValueError(f"{f} simulator manifest mismatch; use a fresh "
                             "variant/config-specific pair_dir")
    have = sum(len(torch.load(f, weights_only=True)["poly2"]) for f in files)
    k = have // CHUNK
    while have < n:
        t0 = time.time()
        lo, hi = k * CHUNK, min((k + 1) * CHUNK, n)
        th = bank_theta[lo:hi]
        polys, totals = [], []
        for j in range(0, th.shape[0], batch):
            out = sim.simulate(th[j:j + batch], subset="All",
                               seed=seed0 + k * 1000 + j)
            polys.append(out["poly"])
            totals.append(out["total"])
        chunk = {"poly2": torch.cat(polys), "total2": torch.cat(totals),
                 "theta_sha256": _theta_sha256(th),
                 "simulator": type(sim).__name__, "seed0": int(seed0),
                 "event_ids": [int(e.event_id) for e in events],
                 "simulator_manifest": sim_manifest}
        tmp = pair_dir / f"chunk_{k:04d}.pt.tmp"
        torch.save(chunk, tmp)
        tmp.rename(pair_dir / f"chunk_{k:04d}.pt")
        have = hi
        k += 1
        if verbose:
            rate = (hi - lo) / (time.time() - t0)
            print(f"pair bank: {have}/{n} ({rate:.1f} sims/s, "
                  f"eta {(n - have) / rate / 60:.0f} min)", flush=True)
    return have


def load_pair_bank(n=None, pair_dir=None, bank_theta=None):
    pair_dir = Path(pair_dir) if pair_dir is not None else PAIR_DIR
    files = sorted(pair_dir.glob("chunk_*.pt"))
    poly2, total2 = [], []
    for k, f in enumerate(files):
        c = torch.load(f, weights_only=True)
        if bank_theta is not None:
            lo, hi = k * CHUNK, min((k + 1) * CHUNK, len(bank_theta))
            if c.get("theta_sha256") != _theta_sha256(bank_theta[lo:hi]):
                raise ValueError(f"theta fingerprint mismatch in {f}")
        poly2.append(c["poly2"])
        total2.append(c["total2"])
    out = {"poly2": torch.cat(poly2), "total2": torch.cat(total2)}
    if n is not None:
        out = {k: v[:n] for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Segment ops over the concatenated polygon vector (grouped by event).
# ---------------------------------------------------------------------------

def _seg_sum(vals, ev_idx, n_ev):
    out = torch.zeros(vals.shape[0], n_ev, device=vals.device, dtype=vals.dtype)
    return out.index_add_(1, ev_idx, vals)


def _seg_max(vals, ev_idx, n_ev):
    out = torch.full((vals.shape[0], n_ev), -1e9, device=vals.device,
                     dtype=vals.dtype)
    out.scatter_reduce_(1, ev_idx[None, :].expand(vals.shape[0], -1), vals,
                        reduce="amax", include_self=True)
    return out


def per_event_energy_score(x, xp, xo, ev_idx, n_ev):
    """Unbiased per-event energy score labels, (B, n_ev).
    x, xp: two simulator draws for the SAME theta; xo: target observation.
    All (B, P) on log(y+10). Events indexed by ev_idx (P,) in [0, n_ev)."""
    n1 = torch.sqrt(_seg_sum((x - xo) ** 2, ev_idx, n_ev) + 1e-12)
    n2 = torch.sqrt(_seg_sum((xp - xo) ** 2, ev_idx, n_ev) + 1e-12)
    n12 = torch.sqrt(_seg_sum((x - xp) ** 2, ev_idx, n_ev) + 1e-12)
    return 0.5 * (n1 + n2) - 0.5 * n12


def per_event_mmd_score(x, xp, xo, ev_idx, n_ev, h2):
    """Per-event RBF-kernel scoring rule (bounded), (B, n_ev). Equals the
    MMD^2 between P_theta and delta_{x_o} up to the constant k(x_o,x_o)=1;
    lower = better fit. Unlike the energy score the per-event penalty
    SATURATES once a miss exceeds the bandwidth (robust to contamination).
    h2 = bandwidth^2 per event (n_ev,)."""
    k_xxp = torch.exp(-_seg_sum((x - xp) ** 2, ev_idx, n_ev) / (2 * h2))
    k_xy = torch.exp(-_seg_sum((x - xo) ** 2, ev_idx, n_ev) / (2 * h2))
    k_xpy = torch.exp(-_seg_sum((xp - xo) ** 2, ev_idx, n_ev) / (2 * h2))
    return k_xxp - k_xy - k_xpy


def median_bandwidth(x1_tr, ev_idx, n_ev, n_pairs=4096, seed=0):
    """Per-event RBF bandwidth by the median heuristic: median over random
    bank pairs of the per-event Euclidean distance. Returns h_e (n_ev,)."""
    torch.manual_seed(seed)
    N = x1_tr.shape[0]
    i = torch.randint(0, N, (n_pairs,))
    j = torch.randint(0, N, (n_pairs,))
    d = torch.sqrt(_seg_sum((x1_tr[i] - x1_tr[j]) ** 2, ev_idx, n_ev) + 1e-12)
    return d.median(dim=0).values.clamp_min(0.1)


def event_weights(xo, ev_idx, n_ev, variant):
    """Per-event cost weights (B, n_ev) as a function of the TARGET only."""
    if variant == "plain":
        return torch.ones(xo.shape[0], n_ev, device=xo.device, dtype=xo.dtype)
    maxlog = _seg_max(xo, ev_idx, n_ev)                # largest polygon per event
    return W_FLOOR + F.relu(maxlog - math.log(SIZE_THRESH + LOG_OFFSET))


def cost_labels(x, xp, xo, ev_idx, n_ev, variant, kind="energy", bandwidth=None):
    """Per-observation cost labels (B,). kind='energy' -> energy score;
    kind='mmd' -> bounded RBF-kernel score with per-event bandwidth."""
    if kind == "mmd":
        s = per_event_mmd_score(x, xp, xo, ev_idx, n_ev, bandwidth ** 2)
    else:
        s = per_event_energy_score(x, xp, xo, ev_idx, n_ev)
    w = event_weights(xo, ev_idx, n_ev, variant)
    return (w * s).sum(dim=1)


# ---------------------------------------------------------------------------
# Amortised cost network  c_psi(theta, x_o).
# ---------------------------------------------------------------------------

class CostNetwork(nn.Module):
    def __init__(self, events, subset="Train", d_ctx=128, d_theta=64,
                 hidden=128, dim=12, transform: ParamTransform | None = None):
        super().__init__()
        self.embedding = HierarchicalEmbedding(events, subset=subset,
                                               d_out=d_ctx, use_poly=True)
        self.transform = transform or ParamTransform(dim, UNIFORM_BOUNDS)
        self.theta_net = mlp(dim, d_theta, hidden)
        self.mix_net = mlp(d_theta + d_ctx, 1, hidden)
        self.dim = dim
        self.register_buffer("z_mean", torch.zeros(dim))
        self.register_buffer("z_std", torch.ones(dim))
        self.register_buffer("label_mean", torch.zeros(()))
        self.register_buffer("label_std", torch.ones(()))

    def set_theta_standardisation(self, theta):
        z, _ = self.transform.forward(theta)
        self.z_mean.copy_(z.mean(0))
        self.z_std.copy_(z.std(0).clamp_min(1e-6))

    def set_label_standardisation(self, labels):
        self.label_mean.copy_(labels.mean())
        self.label_std.copy_(labels.std().clamp_min(1e-6))

    def _head(self, theta, ctx):
        z, _ = self.transform.forward(theta)
        z = (z - self.z_mean) / self.z_std
        te = self.theta_net(z)
        if ctx.ndim == 1:
            ctx = ctx[None, :].expand(theta.shape[0], -1)
        out = self.mix_net(torch.cat([te, ctx], dim=-1)).squeeze(-1)
        return out * self.label_std + self.label_mean

    def forward(self, theta, poly_x, event_x):
        return self._head(theta, self.embedding(poly_x, event_x))

    @torch.no_grad()
    def context(self, poly_x_o, event_x_o):
        return self.embedding(poly_x_o, event_x_o)[0]

    def cost_given_ctx(self, theta, ctx):
        return self._head(theta, ctx)


def train_cost_net(net, theta, poly1_tr, poly2_tr, total1_tr, ev_idx, n_ev,
                   variant, *, kind="energy", bandwidth=None, val_frac=0.1,
                   batch=512, lr=5e-4, max_epochs=200, patience=15, seed=0,
                   verbose=True):
    """Regress c_psi on energy-score labels. Poly arrays stay on CPU (large);
    minibatches move to device. Targets x_o are prior-predictive draws
    (shuffled bank draw-1)."""
    torch.manual_seed(seed)
    dev = _device()
    n = theta.shape[0]
    perm = torch.randperm(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    net.set_theta_standardisation(theta)
    net.embedding.set_standardisation(poly1_tr, total1_tr)
    # label standardisation from a random pairing
    j0 = torch.randperm(n)[:4096]
    i0 = torch.randperm(n)[:4096]
    lab0 = cost_labels(poly1_tr[i0], poly2_tr[i0], poly1_tr[j0], ev_idx, n_ev,
                       variant, kind=kind, bandwidth=bandwidth)
    net.set_label_standardisation(lab0)

    net.to(dev)
    theta_d = theta.to(dev)
    ev_d = ev_idx.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    import copy
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}

    def batch_loss(bi, bj):
        # labels on CPU (segment ops), inputs to device
        lab = cost_labels(poly1_tr[bi], poly2_tr[bi], poly1_tr[bj], ev_idx,
                          n_ev, variant, kind=kind, bandwidth=bandwidth).to(dev)
        px = poly1_tr[bj].to(dev)
        ex = total1_tr[bj].to(dev)
        pred = net(theta_d[bi.to(dev)], px, ex)
        return F.mse_loss(pred, lab)

    for epoch in range(max_epochs):
        net.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        jdx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            bi = idx[k:k + batch]
            bj = jdx[k:k + batch][:len(bi)]
            if len(bj) < len(bi):
                bi = bi[:len(bj)]
            loss = batch_loss(bi, bj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(bi)
            nb += len(bi)
        train_loss = tot / nb

        net.eval()
        with torch.no_grad():
            vj = val_idx[torch.randperm(len(val_idx))]
            vl, nv = 0.0, 0
            for k in range(0, len(val_idx), 4096):
                bi = val_idx[k:k + 4096]
                bj = vj[k:k + 4096][:len(bi)]
                if len(bj) < len(bi):
                    bi = bi[:len(bj)]
                vl += batch_loss(bi, bj).item() * len(bi)
                nv += len(bi)
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        if val_loss < best - 1e-5:
            best, bad, best_state = val_loss, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or bad >= patience):
            print(f"cost-net epoch {epoch:3d}  train {train_loss:.4f}  "
                  f"val {val_loss:.4f} (best {best:.4f}, bad {bad}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.cpu().eval()
    hist["best_val"] = best
    return hist


# ---------------------------------------------------------------------------
# Generalized posterior:  pi(theta) exp(-beta c_psi(theta, x_o)),  RWM sampler.
# ---------------------------------------------------------------------------

class GBIPosterior:
    def __init__(self, net: CostNetwork, transform: ParamTransform):
        self.net = net.cpu().eval()
        self.tr = transform

    def _theta_and_logprior(self, z):
        """z (C, dim) -> theta (C, dim), log[pi(theta)|dtheta/dz|] (C,)
        (uniform density constant dropped)."""
        is_unif = self.tr.is_unif
        lo, hi = self.tr.lo, self.tr.hi
        u = torch.sigmoid(z)
        theta = torch.where(is_unif, lo + u * (hi - lo), z)
        logvol = torch.where(
            is_unif, torch.log(hi - lo) + F.logsigmoid(z) + F.logsigmoid(-z),
            torch.zeros_like(z))
        lap = -torch.abs(z) / LAPLACE_SCALE - math.log(2 * LAPLACE_SCALE)
        logprior = torch.where(~is_unif, lap, torch.zeros_like(z))
        return theta, (logvol + logprior).sum(1)

    @torch.no_grad()
    def log_target(self, z, ctx, beta):
        theta, lp = self._theta_and_logprior(z)
        return lp - beta * self.net.cost_given_ctx(theta, ctx)

    @torch.no_grad()
    def sample(self, ctx, beta, n_chains=200, n_iter=6000, burn=2000, thin=5,
               seed=0, verbose=False):
        torch.manual_seed(seed)
        theta0 = Prior().sample(n_chains)[:, :self.tr.dim]
        z, _ = self.tr.forward(theta0)
        step = 0.4
        prop_sd = torch.ones(self.tr.dim)
        logp = self.log_target(z, ctx, beta)
        samples, acc, tried = [], 0, 0
        for it in range(n_iter):
            zp = z + step * prop_sd * torch.randn_like(z)
            lpp = self.log_target(zp, ctx, beta)
            a = torch.log(torch.rand(z.shape[0])) < (lpp - logp)
            z = torch.where(a[:, None], zp, z)
            logp = torch.where(a, lpp, logp)
            acc += int(a.sum())
            tried += z.shape[0]
            if it < burn and (it + 1) % 100 == 0:
                rate = acc / tried
                step *= math.exp(0.6 * (rate - 0.234))
                prop_sd = z.std(0).clamp_min(1e-3)
                acc, tried = 0, 0
            if it >= burn and (it - burn) % thin == 0:
                theta, _ = self._theta_and_logprior(z)
                samples.append(theta.clone())
            if verbose and it % 1000 == 0:
                print(f"  gbi mcmc it {it}: logp {logp.mean():.1f}, "
                      f"step {step:.3f}", flush=True)
        return torch.cat(samples, dim=0)


def renumber_events(ev_idx_all, keep_mask):
    """ev_idx_all (P,) event index per polygon over ALL events; keep_mask over
    events. Returns (kept-poly boolean, renumbered event idx 0..n_keep-1)."""
    poly_keep = keep_mask[ev_idx_all]
    kept_events = torch.where(keep_mask)[0]
    remap = torch.full((keep_mask.numel(),), -1, dtype=torch.long)
    remap[kept_events] = torch.arange(len(kept_events))
    return poly_keep, remap[ev_idx_all[poly_keep]]
