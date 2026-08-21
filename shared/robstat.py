"""Learned robust summary statistics (Huang, Bharti, Souza, Acerbi & Kaski,
"Learning Robust Statistics for Simulation-based Inference under Model
Misspecification", NeurIPS 2023).

The method in one line: train the embedding with

    L = L_NPE + lambda * MMD^2( s(simulated) , s(real) )

so that summary directions whose real distribution does not match the
simulated one are penalised, and the flow is pushed to condition on the
directions where simulator and reality agree. Unlike everything in Phase 5,
this objective READS the real observation during training -- it does not merely
condition on it at inference time.

**The adaptation, stated plainly.** The paper assumes a sample of real datasets
so that MMD has two distributions to compare. This project has exactly one real
observation. What it does have is hierarchy: the embedding turns the
observation into one token per event, and events are exchangeable given their
covariates. So the comparison is between

    {tokens of the 113 train events under a bank simulation}   (many per batch)
    {tokens of the 113 train events under the real data}       (113 points)

i.e. a two-sample test between mixtures over the same event set. It is a
weaker signal than the paper's setting (one real draw per event, not many), and
the right way to read a small fitted MMD is "the real event tokens are not
distinguishable from simulated ones at this sample size", not "the model is
correct".

**Circularity.** The regulariser sees the real TRAIN observation, so train-set
metrics are no longer an out-of-sample statement about anything. The 57 test
events are the only clean evaluation left. They are protected structurally, not
by convention: the embedding is constructed with subset="Train" and therefore
has no parameters, buffers or tokens for a test event at all.

lambda = 0 must recover ordinary NPE exactly. `train_npe_robstat` is
deliberately a line-by-line copy of `npe.train_npe` with one `if lam > 0`
block, so at lambda = 0 no extra tensor is allocated and no RNG is consumed --
bit-identical, which `scripts/phase6_checks.py` asserts rather than assumes.
"""
import copy
import time

import torch
import torch.nn as nn

from .config import resolve_train_device

BW_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)


def _sqdist(x, y):
    return torch.cdist(x, y, p=2).pow(2)


def median_bandwidth(x, max_n=512):
    """Median pairwise distance heuristic, computed on a subsample."""
    n = min(x.shape[0], max_n)
    z = x[:n].detach()
    d = _sqdist(z, z).clamp_min(0).sqrt()
    iu = torch.triu_indices(n, n, offset=1, device=x.device)
    med = d[iu[0], iu[1]].median()
    return med.clamp_min(1e-6)


def mmd2(x, y, bandwidth, scales=BW_SCALES, unbiased=True):
    """Multi-bandwidth Gaussian MMD^2 between point sets x (n, d), y (m, d).

    The mixture of bandwidths is the same fix as ACE v2's kernel: a single
    median bandwidth saturates once the two samples are more than a bandwidth
    apart, which flattens the gradient exactly where the misspecification is
    largest. Unbiased (diagonal-excluded) estimator by default, so the value is
    comparable across the lambda sweep and can legitimately go slightly
    negative when the samples are indistinguishable.
    """
    n, m = x.shape[0], y.shape[0]
    dxx, dyy, dxy = _sqdist(x, x), _sqdist(y, y), _sqdist(x, y)
    kxx = kyy = kxy = 0.0
    for s in scales:
        h2 = 2.0 * (bandwidth * s) ** 2
        kxx = kxx + torch.exp(-dxx / h2)
        kyy = kyy + torch.exp(-dyy / h2)
        kxy = kxy + torch.exp(-dxy / h2)
    L = len(scales)
    kxx, kyy, kxy = kxx / L, kyy / L, kxy / L
    if unbiased and n > 1 and m > 1:
        sxx = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
        syy = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    else:
        sxx, syy = kxx.mean(), kyy.mean()
    return sxx + syy - 2.0 * kxy.mean()


def token_mmd(model, poly_b, event_b, poly_o, event_o, *, n_tokens=1024,
              scales=BW_SCALES, generator=None):
    """MMD^2 between the batch's simulated event tokens and the real ones.

    Both sides carry gradient: the penalty shapes the shared embedding, and
    only a direction that moves BOTH distributions can reduce it.
    """
    ts = model.embedding.event_tokens(poly_b, event_b)          # (B, E, d)
    ts = ts.reshape(-1, ts.shape[-1])
    to = model.embedding.event_tokens(poly_o, event_o)          # (1, E, d)
    to = to.reshape(-1, to.shape[-1])
    if ts.shape[0] > n_tokens:
        idx = torch.randint(ts.shape[0], (n_tokens,), device=ts.device,
                            generator=generator)
        ts = ts[idx]
    bw = median_bandwidth(torch.cat([ts, to], dim=0))
    return mmd2(ts, to, bw, scales)


def train_npe_robstat(model, theta, poly_x, event_x, *, obs_poly, obs_event,
                      lam=0.0, n_tokens=1024, scales=BW_SCALES,
                      val_frac=0.1, batch_size=512, lr=5e-4, max_epochs=300,
                      patience=20, seed=0, verbose=True, log_every=5):
    """NPE training with the MMD summary-robustness penalty.

    Structurally identical to `npe.train_npe`; the only difference is the
    `if lam > 0` block. Early stopping uses the plain validation NLL, NOT the
    penalised objective, so every row in the lambda sweep is stopped by the
    same criterion and the rows stay comparable.
    """
    torch.manual_seed(seed)
    dev = resolve_train_device()
    n = theta.shape[0]
    n_val = int(n * val_frac)
    perm = torch.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model.embedding.set_standardisation(poly_x, event_x)
    z, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(z)

    model.to(dev)
    theta_d = theta.to(dev)
    poly_d = poly_x.to(dev) if poly_x is not None else None
    event_d = event_x.to(dev)
    obs_poly_d = obs_poly.to(dev) if obs_poly is not None else None
    obs_event_d = obs_event.to(dev)

    def _pd(b):
        return poly_d[b] if poly_d is not None else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)

    best_val, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": [], "mmd": []}
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb, mtot = 0.0, 0, 0.0
        for k in range(0, len(idx), batch_size):
            b = idx[k: k + batch_size].to(dev)
            nll = -model.log_prob(theta_d[b], _pd(b), event_d[b]).mean()
            loss = nll
            if lam > 0:
                m = token_mmd(model, _pd(b), event_d[b], obs_poly_d,
                              obs_event_d, n_tokens=n_tokens, scales=scales)
                loss = loss + lam * m
                mtot += float(m.detach()) * len(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += nll.item() * len(b)
            nb += len(b)
        train_loss = tot / nb

        model.eval()
        with torch.no_grad():
            vl, nv = 0.0, 0
            for k in range(0, n_val, 4096):
                b = val_idx[k: k + 4096].to(dev)
                vl += -model.log_prob(theta_d[b], _pd(b), event_d[b]).mean().item() * len(b)
                nv += len(b)
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        hist["mmd"].append(mtot / nb)

        if val_loss < best_val - 1e-4:
            best_val, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f} "
                  f"(best {best_val:.4f}, bad {bad})  mmd {hist['mmd'][-1]:.5f} "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    hist["best_val"] = best_val
    return hist


@torch.no_grad()
def direction_report(model, poly_x, event_x, obs_poly, obs_event, n_sims=512):
    """Per-coordinate discrepancy between real and simulated event tokens.

    Returns a dict of (d_event,) tensors:
        sd        spread of the coordinate across simulated tokens
        gap       (mean_real - mean_sim) / sd  -- signed, in simulated sd units
        ks        two-sample KS statistic, real tokens vs simulated tokens

    A direction the penalty has down-weighted should show a shrinking |gap| and
    ks across the lambda sweep. `sd` is reported alongside because there are two
    ways to reduce a discrepancy -- move the real and simulated distributions
    together, or collapse the direction entirely -- and only the report
    distinguishes them.
    """
    model.eval()
    ts = model.embedding.event_tokens(poly_x[:n_sims] if poly_x is not None
                                      else None, event_x[:n_sims])
    ts = ts.reshape(-1, ts.shape[-1])
    to = model.embedding.event_tokens(obs_poly, obs_event).reshape(-1,
                                                                   ts.shape[-1])
    sd = ts.std(0).clamp_min(1e-9)
    gap = (to.mean(0) - ts.mean(0)) / sd
    d, n, m = ts.shape[1], ts.shape[0], to.shape[0]
    ks = torch.empty(d)
    for j in range(d):
        a = torch.sort(ts[:, j]).values.contiguous()
        b = torch.sort(to[:, j]).values.contiguous()
        pooled = torch.cat([a, b])
        fa = torch.searchsorted(a, pooled, right=True).float() / n
        fb = torch.searchsorted(b, pooled, right=True).float() / m
        ks[j] = (fa - fb).abs().max()
    return {"sd": sd.cpu(), "gap": gap.cpu(), "ks": ks.cpu()}


@torch.no_grad()
def name_directions(model, poly_x, event_x, summary, n_sims=512):
    """Correlate each token coordinate with named per-event statistics.

    `summary` is (N, E, C) interpretable per-event summaries (the Phase 6 RNPE
    channels). Returns (d_event, C) correlations across the pooled (sim, event)
    tokens, which is what lets a down-weighted DIRECTION be reported as a
    down-weighted STATISTIC rather than as an anonymous coordinate index.
    """
    ts = model.embedding.event_tokens(poly_x[:n_sims] if poly_x is not None
                                      else None, event_x[:n_sims])
    n, E, d = ts.shape
    ts = ts.reshape(n * E, d)
    sm = summary[:n].reshape(n * E, summary.shape[-1])
    a = ts - ts.mean(0)
    b = sm - sm.mean(0)
    num = a.T @ b
    den = (a.pow(2).sum(0).sqrt()[:, None] * b.pow(2).sum(0).sqrt()[None, :])
    return (num / den.clamp_min(1e-12)).cpu()
