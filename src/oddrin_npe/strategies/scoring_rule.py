"""Scoring-rule-trained flow = amortised variational Generalized Bayes.

The "best-of-both" candidate from the GBI study: keep a conditional flow
q_phi(theta | x) (a density -> sharp by construction, instant amortised
posterior for ANY x), but train it to approximate the *robust generalized*
target instead of the likelihood posterior:

    pi_GBI(theta | x) prop_to  pi(theta) exp(-beta c_psi(theta, x))

where c_psi is the trained amortised scoring-rule cost (energy or bounded
RBF-MMD, optionally size-weighted). This is amortised generalized Bayes via
NPE: for each prior-predictive context x we do reparameterised reverse-KL
variational inference against the (differentiable, known-up-to-constant)
Gibbs target. The robustness / event-weighting live entirely in c_psi; the
flow contributes sharpness and O(1) inference.

Objective (reverse KL, uniform-prior constant dropped):
    min_phi  E_x E_{theta ~ q_phi(.|x)} [ log q_phi(theta|x)
                                          + beta c_psi(theta, x)
                                          - log pi_Laplace(theta) ]
Gradients via the reparameterised sampling path flow.push_base_grad.
"""
import copy
import math
import time

import torch

from ..core.config import LAPLACE_SCALE
from .npe import NPEModel, _device
from ..core.priors import Prior


def laplace_logprior(theta):
    """log pi over the 8 Laplace(0, LAPLACE_SCALE) beta dims (4:12); the 4
    uniform dims are constant inside the box (enforced by the flow) and drop."""
    b = theta[:, 4:12]
    return (-b.abs() / LAPLACE_SCALE - math.log(2 * LAPLACE_SCALE)).sum(1)


def init_flow_standardisation(flow: NPEModel, n=20000, seed=0):
    """Set the NSF z-standardisation from prior samples (defines the working
    scale; the flow starts near the prior and moves toward the target)."""
    torch.manual_seed(seed)
    theta = Prior().sample(n)[:, :flow.flow.dim]
    z, _ = flow.flow.transform.forward(theta)
    flow.flow.set_standardisation(z)


def _vi_loss(flow, cost_net, poly_b, total_b, beta, k_samples):
    """Reparameterised reverse-KL estimate for a batch of contexts."""
    with torch.no_grad():
        ctx_c = cost_net.embedding(poly_b, total_b)      # frozen cost embedding
    ctx_q = flow.embedding(poly_b, total_b)              # trainable flow embed
    ctx_q = ctx_q.repeat_interleave(k_samples, 0)
    ctx_c = ctx_c.repeat_interleave(k_samples, 0)
    u = torch.randn(ctx_q.shape[0], flow.flow.dim, device=ctx_q.device)
    theta = flow.flow.push_base_grad(u, ctx_q)           # (B*K, dim) reparam
    logq = flow.flow.log_prob(theta, ctx_q)              # (B*K,)
    cost = cost_net.cost_given_ctx(theta, ctx_c)         # (B*K,)
    logprior = laplace_logprior(theta)
    return (logq + beta * cost - logprior).mean()


def train_vigbi(flow: NPEModel, cost_net, poly_tr, total_tr, beta, *,
                k_samples=8, batch=256, lr=5e-4, max_epochs=120, patience=12,
                seed=0, verbose=True, log_every=5):
    """Amortised variational GBI. poly_tr/total_tr are the bank's TRAIN-event
    observation columns (the prior-predictive contexts). cost_net is frozen."""
    torch.manual_seed(seed)
    dev = _device()
    n = poly_tr.shape[0]
    perm = torch.randperm(n)
    n_val = int(0.1 * n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    flow.embedding.set_standardisation(poly_tr, total_tr)
    init_flow_standardisation(flow)
    flow.to(dev)
    cost_net.to(dev).eval()
    for p in cost_net.parameters():
        p.requires_grad_(False)

    poly_d = poly_tr.to(dev)
    total_d = total_tr.to(dev)
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    best, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}

    for epoch in range(max_epochs):
        flow.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch]
            loss = _vi_loss(flow, cost_net, poly_d[b], total_d[b], beta, k_samples)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            nb += len(b)
        train_loss = tot / nb

        flow.eval()
        with torch.no_grad():
            vl, nv = 0.0, 0
            for k in range(0, n_val, batch):
                b = val_idx[k:k + batch]
                vl += _vi_loss(flow, cost_net, poly_d[b], total_d[b], beta,
                               k_samples).item() * len(b)
                nv += len(b)
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)
        if val_loss < best - 1e-4:
            best, bad, best_state = val_loss, 0, copy.deepcopy(flow.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"vigbi(beta={beta}) epoch {epoch:3d}  train {train_loss:.4f} "
                  f"val {val_loss:.4f} (best {best:.4f}, bad {bad}) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        flow.load_state_dict(best_state)
    flow.cpu().eval()
    hist["best_val"] = best
    return hist
