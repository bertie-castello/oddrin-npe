"""Amortised generalized Bayes via NPE  (Sun, Nicholls & Lee, ICML 2026):
a single (x, beta)-conditioned neural posterior for the whole POWER-POSTERIOR
family

    p_beta(theta | x)  prop_to  pi(theta) p(x | theta)^beta ,

so that sweeping the robustness temperature costs one forward pass instead of
one MCMC run per beta.

HOW THIS DIFFERS FROM WHAT THE PROJECT ALREADY HAS
--------------------------------------------------
`gbi.py` / `ace.py` temper a SCORING RULE (energy / MMD); `srflow.py` fits a
flow to that Gibbs target by reverse KL. Sun et al. temper the LIKELIHOOD
itself, and fit by FORWARD KL. That matters here because the study's champion
(npe_student) is a likelihood-trained flow: beta < 1 is the robustness dial for
that family, and until now the project had no way to turn it. It is also
mass-covering rather than mode-seeking, which is the opposite failure mode to
the one `srflow` hit (it sharpened onto the wrong theta).

THE TWO ROUTES, AND WHICH ONE FITS ODDRIN
-----------------------------------------
Route B -- SNIS-weighted NPE.  Reuse the existing bank; reweight it per beta.
Since p(x|theta) is intractable, the paper offers an NLE instantiation
(m(x) = 1, plug in a learned density) and an NRE one (m(x) = p(x)^{1-beta},
weights prop_to r(theta,x)^{beta-1} for a learned classifier ratio). For a
~1200-dimensional vector of *discrete* polygon counts an NLE is hopeless, so
this module uses the NRE instantiation. No new simulations at all.

Two weightings are provided:

  --weights global       Faithful to the paper: weight the DIAGONAL bank pairs
                         (theta_i, x_i) by r(theta_i, x_i)^{beta-1}, normalised
                         globally per beta.
  --weights conditional  (default) Our lower-variance version. For a fixed
                         context x_j the target is pi(theta) p(x_j|theta)^beta,
                         and the bank's thetas are exactly prior draws, so with
                         proposal pi the weight is r(theta, x_j)^beta,
                         normalised WITHIN that context. This cancels the
                         x-specific log p(x) term that makes the global weights
                         degenerate in high dimension. Both estimate the same
                         forward KL; `ess_report` prints the effective sample
                         size of each so the difference is visible, not assumed.

Route A -- tempered-joint synthesis.  Learn the joint score of the base joint
p(z, s) by denoising score matching and run short annealed Langevin at each
beta to synthesise tempered pairs, using

    grad log[pi(z) p(s|z)^beta] = (1-beta) grad log pi(z) + beta grad log p(z,s)

(the identity that lets one learned joint score serve every beta), then fit the
beta-conditioned NPE on those pairs by plain MLE. Route A is run on the SUMMARY
space (per event: log total, log largest polygon), not the raw polygon vector:
Langevin dynamics in a 1200-dimensional space of log-counts with a large atom
at zero would synthesise points nowhere near the simulator manifold, which is a
real limitation of the route for discrete high-dimensional x and is reported as
such. On summaries it is well posed, and it gives an independent check on
Route B that shares none of its machinery.
"""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (LAPLACE_SCALE, N_PARAMS, UNIFORM_BOUNDS,
                     resolve_train_device)
from .embedding import HierarchicalEmbedding, mlp
from .flows import NSF, ParamTransform

DEFAULT_BETAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def _device():
    return resolve_train_device()


def beta_features(beta, n, device):
    """(n, 2) conditioning features for a scalar or per-row beta."""
    b = torch.as_tensor(beta, dtype=torch.float32, device=device)
    if b.ndim == 0:
        b = b.expand(n)
    return torch.stack([torch.log(b.clamp_min(1e-6)), b - 1.0], dim=-1)


# ===========================================================================
# Neural ratio estimator:  log r(theta, x) = log p(x|theta) - log p(x)
# ===========================================================================

class RatioNetwork(nn.Module):
    """Binary classifier separating joint pairs from shuffled (marginal) pairs.
    Its logit is a consistent estimate of log r(theta, x) (Hermans et al. 2020).

    The head is separable in (theta, context), so a whole theta-pool can be
    scored against a whole context-batch in one outer-product forward pass --
    which is what the conditional SNIS weighting needs.
    """

    def __init__(self, events, subset="Train", d_ctx=128, d_theta=64,
                 hidden=128, dim=N_PARAMS, transform: ParamTransform | None = None):
        super().__init__()
        self.embedding = HierarchicalEmbedding(events, subset=subset,
                                               d_out=d_ctx, use_poly=True)
        self.transform = transform or ParamTransform(dim, UNIFORM_BOUNDS)
        self.theta_net = mlp(dim, d_theta, hidden)
        self.head = mlp(d_theta + d_ctx, 1, hidden)
        self.dim = dim
        self.register_buffer("z_mean", torch.zeros(dim))
        self.register_buffer("z_std", torch.ones(dim))

    def set_theta_standardisation(self, theta):
        z, _ = self.transform.forward(theta)
        self.z_mean.copy_(z.mean(0))
        self.z_std.copy_(z.std(0).clamp_min(1e-6))

    def theta_embed(self, theta):
        z, _ = self.transform.forward(theta)
        return self.theta_net((z - self.z_mean) / self.z_std)

    def context(self, poly_x, event_x):
        return self.embedding(poly_x, event_x)

    def log_ratio_pairs(self, theta, ctx):
        """Diagonal: theta (B, dim), ctx (B, d_ctx) -> (B,)."""
        return self.head(torch.cat([self.theta_embed(theta), ctx], dim=-1)).squeeze(-1)

    def log_ratio_grid(self, theta_pool, ctx):
        """theta_pool (K, dim), ctx (B, d_ctx) -> (B, K)."""
        te = self.theta_embed(theta_pool)                     # (K, d_theta)
        B, K = ctx.shape[0], te.shape[0]
        h = torch.cat([te[None, :, :].expand(B, -1, -1),
                       ctx[:, None, :].expand(-1, K, -1)], dim=-1)
        return self.head(h).squeeze(-1)


def train_ratio_net(net: RatioNetwork, theta, poly_x, event_x, *, val_frac=0.1,
                    batch=512, lr=5e-4, max_epochs=150, patience=15, seed=0,
                    verbose=True, log_every=5):
    """Standard NRE training: BCE with in-batch shuffling for the marginal
    class. Reports validation accuracy, which is the honest health check --
    an accuracy pinned at 1.0 means the classifier is saturated and its logit
    is only a lower bound on log r."""
    torch.manual_seed(seed)
    dev = _device()
    n = theta.shape[0]
    perm = torch.randperm(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    net.set_theta_standardisation(theta)
    net.embedding.set_standardisation(poly_x, event_x)
    net.to(dev)
    theta_d, poly_d, event_d = theta.to(dev), poly_x.to(dev), event_x.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": [], "acc": []}

    def _loss_acc(b):
        ctx = net.context(poly_d[b], event_d[b])
        shuf = b[torch.randperm(len(b), device=b.device)]
        pos = net.log_ratio_pairs(theta_d[b], ctx)
        neg = net.log_ratio_pairs(theta_d[shuf], ctx)
        logits = torch.cat([pos, neg])
        y = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
        acc = ((logits > 0).float() == y).float().mean()
        return F.binary_cross_entropy_with_logits(logits, y), acc

    for epoch in range(max_epochs):
        net.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch].to(dev)
            if len(b) < 8:
                continue
            loss, _ = _loss_acc(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            nb += len(b)
        train_loss = tot / max(nb, 1)

        net.eval()
        with torch.no_grad():
            vl, va, nv = 0.0, 0.0, 0
            for k in range(0, n_val, 2048):
                b = val_idx[k:k + 2048].to(dev)
                if len(b) < 8:
                    continue
                l, a = _loss_acc(b)
                vl += l.item() * len(b)
                va += a.item() * len(b)
                nv += len(b)
            val_loss, val_acc = vl / max(nv, 1), va / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        hist["acc"].append(val_acc)
        if val_loss < best - 1e-5:
            best, bad, best_state = val_loss, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"nre epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f} "
                  f"acc {val_acc:.3f} (best {best:.4f}, bad {bad}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.cpu().eval()
    hist["best_val"] = best
    hist["best_acc"] = hist["acc"][int(torch.tensor(hist["val"]).argmin())]
    return hist


# ===========================================================================
# beta-conditioned neural posterior
# ===========================================================================

class SummaryEncoder(nn.Module):
    """MLP context encoder for Route A (summaries instead of raw polygons)."""

    def __init__(self, d_in, d_out=128, hidden=256):
        super().__init__()
        self.net = mlp(d_in, d_out, hidden)
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("std", torch.ones(d_in))
        self.d_out = d_out

    def set_standardisation(self, s):
        self.mean.copy_(s.mean(0))
        self.std.copy_(s.std(0).clamp_min(1e-6))

    def forward(self, s):
        return self.net((s - self.mean) / self.std)


class BetaNPE(nn.Module):
    """q_phi(theta | x, beta): the observation embedding with two extra
    conditioning channels (log beta, beta - 1) appended to the context."""

    def __init__(self, encoder, dim=N_PARAMS, d_ctx=128, n_layers=8, n_bins=8,
                 hidden=128, transform: ParamTransform | None = None):
        super().__init__()
        self.encoder = encoder
        self.flow = NSF(dim=dim, ctx_dim=d_ctx + 2, n_layers=n_layers,
                        n_bins=n_bins, hidden=hidden, transform=transform)
        self.dim = dim
        self.hparams = {"dim": dim, "d_ctx": d_ctx, "n_layers": n_layers,
                        "n_bins": n_bins, "hidden": hidden}

    def context(self, *x):
        return self.encoder(*x)

    def ctx_with_beta(self, ctx, beta):
        return torch.cat([ctx, beta_features(beta, ctx.shape[0], ctx.device)],
                         dim=-1)

    def log_prob_ctx(self, theta, ctx, beta):
        return self.flow.log_prob(theta, self.ctx_with_beta(ctx, beta))

    @torch.no_grad()
    def sample_ctx(self, n, ctx_single, beta, batch=2000):
        """ctx_single (d_ctx,) -> (n, dim) draws from q(theta | x, beta)."""
        c = self.ctx_with_beta(ctx_single[None, :], beta)[0]
        out = []
        for k in range(0, n, batch):
            out.append(self.flow.sample(min(batch, n - k), c))
        return torch.cat(out)


def save_beta_npe(model: BetaNPE, path, meta=None):
    tr = model.flow.transform
    bounds = {int(i): (tr.lo[i].item(), tr.hi[i].item())
              for i in torch.where(tr.is_unif)[0]}
    torch.save({"state": model.state_dict(), "hparams": model.hparams,
                "bounds": bounds, "meta": meta or {}}, path)


def load_beta_npe(path, encoder_factory):
    ckpt = torch.load(path, weights_only=False)
    tr = ParamTransform(ckpt["hparams"]["dim"], ckpt["bounds"])
    model = BetaNPE(encoder_factory(), transform=tr, **ckpt["hparams"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["meta"]


# ===========================================================================
# Route B -- SNIS weights
# ===========================================================================

def ess_of(logw, dim=-1):
    """Effective sample size of self-normalised weights, from log-weights."""
    w = torch.softmax(logw, dim=dim)
    return 1.0 / (w ** 2).sum(dim=dim)


def truncate_logw(logw, dim=-1):
    """Ionides (2008) truncated importance sampling: cap weights at
    sqrt(N) * mean. Bounds the variance at the price of a small bias, and is
    what keeps a single bank draw from owning the whole gradient."""
    n = logw.shape[dim]
    cap = torch.logsumexp(logw, dim=dim, keepdim=True) - math.log(n) \
        + 0.5 * math.log(n)
    return torch.minimum(logw, cap)


def train_beta_npe_snis(model: BetaNPE, ratio_net: RatioNetwork, theta,
                        poly_x, event_x, *, betas=DEFAULT_BETAS,
                        mode="conditional", pool_size=128, batch=128,
                        contexts_per_epoch=8192, lr=5e-4, max_epochs=80,
                        patience=10, val_frac=0.1, truncate=True, seed=0,
                        verbose=True, log_every=2):
    """Route B: fit q_phi(theta | x, beta) by SNIS-weighted forward KL.

    mode='conditional' (default): for each context x_j, weight a pool of prior
        theta draws by r(theta_k, x_j)^beta, normalised over the pool.
    mode='global': the paper's version -- weight the diagonal pairs by
        r(theta_i, x_i)^{beta-1}, normalised over the batch.

    Returns a history dict including per-beta effective sample sizes.
    """
    torch.manual_seed(seed)
    dev = _device()
    n = theta.shape[0]
    perm = torch.randperm(n)
    n_val = max(int(n * val_frac), batch)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model.encoder.set_standardisation(poly_x, event_x)
    z, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(z)
    model.to(dev)
    ratio_net.to(dev).eval()
    for p in ratio_net.parameters():
        p.requires_grad_(False)

    theta_d, poly_d, event_d = theta.to(dev), poly_x.to(dev), event_x.to(dev)

    # fixed theta-pool for the conditional weighting: prior draws, which is
    # exactly what the bank's thetas are
    pool_idx = torch.randperm(n)[:pool_size]
    pool_theta = theta_d[pool_idx.to(dev)]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    betas = [float(b) for b in betas]
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": [], "ess": {b: [] for b in betas}}

    def _batch_loss(b, beta, collect_ess=None):
        ctx_r = ratio_net.context(poly_d[b], event_d[b])
        ctx_q = model.context(poly_d[b], event_d[b])
        if mode == "conditional":
            logr = ratio_net.log_ratio_grid(pool_theta, ctx_r)     # (B, K)
            logw = beta * logr
            if truncate:
                logw = truncate_logw(logw, dim=1)
            w = torch.softmax(logw, dim=1)                          # (B, K)
            if collect_ess is not None:
                collect_ess.append(float(ess_of(logw, dim=1).mean()))
            B, K = w.shape
            th = pool_theta[None, :, :].expand(B, -1, -1).reshape(B * K, -1)
            cx = ctx_q[:, None, :].expand(-1, K, -1).reshape(B * K, -1)
            logq = model.log_prob_ctx(th, cx, beta).view(B, K)
            return -(w * logq).sum(dim=1).mean()
        logr = ratio_net.log_ratio_pairs(theta_d[b], ctx_r)         # (B,)
        logw = (beta - 1.0) * logr
        if truncate:
            logw = truncate_logw(logw, dim=0)
        w = torch.softmax(logw, dim=0)
        if collect_ess is not None:
            collect_ess.append(float(ess_of(logw, dim=0)))
        logq = model.log_prob_ctx(theta_d[b], ctx_q, beta)
        return -(w * logq).sum()

    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))][:contexts_per_epoch]
        tot, nb = 0.0, 0
        ess_ep = {b: [] for b in betas}
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch].to(dev)
            if len(b) < 8:
                continue
            beta = betas[int(torch.randint(0, len(betas), ()))]
            loss = _batch_loss(b, beta, ess_ep[beta])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        train_loss = tot / max(nb, 1)

        model.eval()
        with torch.no_grad():
            vl, nv = 0.0, 0
            for k in range(0, min(n_val, 4 * batch), batch):
                b = val_idx[k:k + batch].to(dev)
                if len(b) < 8:
                    continue
                for beta in betas:
                    vl += _batch_loss(b, beta).item()
                    nv += 1
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        for b_, v in ess_ep.items():
            if v:
                hist["ess"][b_].append(sum(v) / len(v))
        if val_loss < best - 1e-4:
            best, bad, best_state = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            ess_txt = " ".join(
                f"{b_:g}:{(hist['ess'][b_][-1] if hist['ess'][b_] else float('nan')):.0f}"
                for b_ in hist["ess"])
            print(f"pp epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f} "
                  f"(best {best:.4f}, bad {bad})  ess[{ess_txt}] "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    hist["best_val"] = best
    return hist


def ess_report(ratio_net: RatioNetwork, theta, poly_x, event_x, betas,
               pool_size=128, n_ctx=256, seed=0):
    """Diagnose both weightings before committing to a training run.

    In high dimension the global (diagonal) weights are expected to collapse --
    log r has a spread of hundreds of nats across bank draws, so r^{beta-1}
    concentrates on a handful of pairs. Printing both ESS curves is what turns
    that from an assumption into a measurement.
    """
    dev = _device()
    torch.manual_seed(seed)
    ratio_net.to(dev).eval()
    n = theta.shape[0]
    ci = torch.randperm(n)[:n_ctx].to(dev)
    pi_ = torch.randperm(n)[:pool_size].to(dev)
    rows = []
    with torch.no_grad():
        ctx = ratio_net.context(poly_x.to(dev)[ci], event_x.to(dev)[ci])
        logr_diag = ratio_net.log_ratio_pairs(theta.to(dev)[ci], ctx)
        logr_grid = ratio_net.log_ratio_grid(theta.to(dev)[pi_], ctx)
        for b in betas:
            g = float(ess_of((b - 1.0) * logr_diag, dim=0))
            c = float(ess_of(b * logr_grid, dim=1).mean())
            rows.append({"beta": float(b), "ess_global": g, "n_global": n_ctx,
                         "ess_conditional": c, "n_conditional": pool_size})
    ratio_net.cpu()
    return rows, {"logr_sd": float(logr_diag.std()),
                  "logr_range": float(logr_diag.max() - logr_diag.min())}


# ===========================================================================
# Route A -- tempered-joint synthesis by annealed Langevin
# ===========================================================================

class JointScoreNet(nn.Module):
    """Noise-conditional score model s_psi(v, sigma) ~ grad_v log p_sigma(v)
    over the concatenated v = [z_theta, s_summary] (both standardised)."""

    def __init__(self, d_v, hidden=512, depth=4, n_sigma=10, sigma_min=0.05,
                 sigma_max=3.0):
        super().__init__()
        sig = torch.logspace(math.log10(sigma_max), math.log10(sigma_min), n_sigma)
        self.register_buffer("sigmas", sig)
        layers, d = [], d_v + 1
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, d_v)]
        self.net = nn.Sequential(*layers)
        self.d_v = d_v

    def forward(self, v, sigma):
        s = sigma if torch.is_tensor(sigma) else torch.full(
            (v.shape[0],), float(sigma), device=v.device)
        if s.ndim == 0:
            s = s.expand(v.shape[0])
        h = self.net(torch.cat([v, torch.log(s)[:, None]], dim=-1))
        return h / s[:, None]          # NCSN parameterisation: output/sigma


def train_score_net(net: JointScoreNet, v, *, batch=512, lr=1e-3,
                    max_epochs=200, patience=15, val_frac=0.1, seed=0,
                    verbose=True, log_every=10):
    """Denoising score matching, sigma^2-weighted so every noise level
    contributes on the same scale (Song & Ermon 2019)."""
    torch.manual_seed(seed)
    dev = _device()
    n = v.shape[0]
    perm = torch.randperm(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    net.to(dev)
    v_d = v.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}

    def dsm(b):
        x = v_d[b]
        j = torch.randint(0, len(net.sigmas), (len(b),), device=dev)
        s = net.sigmas[j]
        eps = torch.randn_like(x)
        xt = x + s[:, None] * eps
        target = -eps / s[:, None]
        return ((s[:, None] * (net(xt, s) - target)) ** 2).sum(dim=1).mean()

    for epoch in range(max_epochs):
        net.train()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch].to(dev)
            loss = dsm(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            nb += len(b)
        with torch.no_grad():
            net.eval()
            vl = float(dsm(val_idx.to(dev))) if n_val else tot / max(nb, 1)
        sched.step(vl)
        hist["train"].append(tot / max(nb, 1))
        hist["val"].append(vl)
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"score epoch {epoch:3d}  train {hist['train'][-1]:.4f}  "
                  f"val {vl:.4f} (best {best:.4f}, bad {bad})", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    hist["best_val"] = best
    return hist


def prior_score_z(z, transform: ParamTransform):
    """grad_z log pi_z(z), analytic. pi_z is the prior pushed through the
    logit/identity map: uniform dims contribute log sigmoid(z) + log sigmoid(-z)
    (whose gradient is 1 - 2 sigmoid(z)); Laplace dims contribute -|z|/scale."""
    is_unif = transform.is_unif.to(z.device)
    g_unif = 1.0 - 2.0 * torch.sigmoid(z)
    g_lap = -torch.sign(z) / LAPLACE_SCALE
    return torch.where(is_unif, g_unif, g_lap)


@torch.no_grad()
def anneal_langevin(score_net: JointScoreNet, transform: ParamTransform,
                    dim_theta, n, beta, *, z_std, z_mean, n_steps=60, eps=2e-5,
                    seed=0, device=None):
    """Short-run annealed Langevin on the tempered joint.

    v = [z_theta_standardised, s_standardised]. The tempered joint score is
        grad log[pi(z) p(s|z)^beta] = (1-beta) grad log pi(z) + beta * s_psi(v)
    on the theta block and beta * s_psi(v) on the summary block, which is why a
    single learned joint score covers every beta.
    """
    dev = device or _device()
    score_net.to(dev).eval()
    torch.manual_seed(seed)
    v = torch.randn(n, score_net.d_v, device=dev)
    z_std = z_std.to(dev)
    z_mean = z_mean.to(dev)
    sig_last = score_net.sigmas[-1]
    for s in score_net.sigmas:
        step = eps * (s / sig_last) ** 2
        for _ in range(n_steps):
            g = score_net(v, s)
            # prior score in the ORIGINAL z units, chain-ruled to standardised
            z = v[:, :dim_theta] * z_std + z_mean
            gp = prior_score_z(z, transform) * z_std
            g = torch.cat([beta * g[:, :dim_theta] + (1 - beta) * gp,
                           beta * g[:, dim_theta:]], dim=1)
            v = v + 0.5 * step * g + torch.sqrt(step) * torch.randn_like(v)
    return v.cpu()


def train_beta_npe_pairs(model: BetaNPE, theta, s, betas_col, *, batch=512,
                         lr=5e-4, max_epochs=120, patience=12, val_frac=0.1,
                         seed=0, verbose=True, log_every=5):
    """Route A fit: plain conditional MLE on synthesised (theta, s, beta)."""
    torch.manual_seed(seed)
    dev = _device()
    n = theta.shape[0]
    perm = torch.randperm(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    model.encoder.set_standardisation(s)
    z, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(z)
    model.to(dev)
    theta_d, s_d, b_d = theta.to(dev), s.to(dev), betas_col.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}
    for epoch in range(max_epochs):
        model.train()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch].to(dev)
            ctx = model.context(s_d[b])
            loss = -model.log_prob_ctx(theta_d[b], ctx, b_d[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            nb += len(b)
        model.eval()
        with torch.no_grad():
            vl, nv = 0.0, 0
            for k in range(0, n_val, 2048):
                b = val_idx[k:k + 2048].to(dev)
                ctx = model.context(s_d[b])
                vl += -model.log_prob_ctx(theta_d[b], ctx,
                                          b_d[b]).mean().item() * len(b)
                nv += len(b)
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(tot / max(nb, 1))
        hist["val"].append(val_loss)
        if val_loss < best - 1e-4:
            best, bad, best_state = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"routeA epoch {epoch:3d}  train {hist['train'][-1]:.4f}  "
                  f"val {val_loss:.4f} (best {best:.4f}, bad {bad})", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    hist["best_val"] = best
    return hist


__all__ = ["RatioNetwork", "train_ratio_net", "BetaNPE", "SummaryEncoder",
           "train_beta_npe_snis", "train_beta_npe_pairs", "ess_report",
           "ess_of", "truncate_logw", "JointScoreNet", "train_score_net",
           "anneal_langevin", "prior_score_z", "save_beta_npe",
           "load_beta_npe", "beta_features", "DEFAULT_BETAS"]
