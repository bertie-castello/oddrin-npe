"""MMD Posterior Bootstrap  (Dellaporta, Knoblauch, Damoulas & Briol, AISTATS 2022)
run on top of an amortised cost surrogate.

THE METHOD
----------
Bayesian nonparametric learning (Lyddon et al. 2018; Fong et al. 2019) puts a
Dirichlet-process prior on the data-generating distribution P* rather than on
theta, and pushes the DP posterior forward through an M-estimator. With the
kernel scoring rule the M-estimator is the minimum-MMD estimator, giving
Algorithm 1 of the paper: for each replicate b,

    (w_1..w_n, wt_1..wt_T) ~ Dir(1,...,1, alpha/T,...,alpha/T),   xt_k ~ F
    P^(b)  = sum_i w_i delta_{x_i} + sum_k wt_k delta_{xt_k}
    theta^(b) = argmin_theta MMD^2( P^(b), P_theta )

and {theta^(b)} IS the posterior sample. It is embarrassingly parallel, discards
nothing, and -- the property that matters most here -- has **no temperature**.

WHY THIS IS THE RIGHT THING TO TRY NEXT FOR ODDRIN
--------------------------------------------------
The documented failure of the GBI arc (PHASE_LOG) is not the cost estimate
(r = 0.999) but the target: at a coverage-calibrated beta the Gibbs posterior
pi(theta) exp(-beta C) is DIFFUSE, because the bounded-kernel cost surface is
shallow, so the best large-event calibration in the study (npe_mmdw) came with
the worst CRPS. The posterior bootstrap attacks exactly that: uncertainty comes
from randomising the data weights, not from a temperature on a flat surface, so
each replicate contributes a point (an argmin) and the posterior is only as wide
as the M-estimator's sampling variability. If the frontier we mapped is an
artefact of Gibbs-tempering a saturating cost, MMD-PB should sit ABOVE it;
if it is intrinsic to the MMD, MMD-PB will land on it. Either answer is
informative, and the experiment costs no new simulations.

TWO DEPARTURES FROM THE PAPER, BOTH DELIBERATE
----------------------------------------------
1. NON-IID DATA.  The paper's Standing Assumption 2 is x_1:n iid, which gives DP
   conjugacy. ODDRIN's "data points" are the 113 training EVENTS, each with its
   own exposure grid, hazard field and polygon partition, so P_theta differs per
   event and the data are independent but NOT identically distributed. What
   survives is the weighting construction: with a loss that decomposes as
   sum_e l_e(theta), randomising the empirical weights on the loss terms is the
   loss-likelihood bootstrap of Lyddon, Walker & Holmes (2019), which is valid
   for independent non-identically-distributed contributions and reproduces the
   sandwich covariance asymptotically. So this is DP-flavoured but justified as
   a weighted M-estimator bootstrap; the DP-conjugacy derivation does not carry
   over verbatim and the write-up should say so.

2. NON-DIFFERENTIABLE SIMULATOR.  The paper minimises the MMD by stochastic
   gradient descent through a reparameterised simulator G_theta(u). ODDRIN's
   simulator samples Binomial counts, so it is not reparameterisable and there
   is no pathwise gradient. The fix is to reuse the amortised cost network of
   `ace.py`: c_psi(theta, x_o)_e is a *smooth, differentiable* surrogate for the
   per-event kernel score E k(X,X') - 2 E k(X, x_{o,e}), trained once. So

       theta^(b) = argmin_theta  sum_e w_e^(b) c_psi(theta, x_o)_e

   is solved by Adam on the network, with all B replicates optimised as one
   batched tensor. B = 2000 replicates take seconds rather than
   B x (optimiser steps) x (m simulations). `validate_against_simulator` checks
   the surrogate against a Monte-Carlo score at the recovered thetas.

Setting alpha = 0 (the paper's own default) removes the centering measure and
makes this the Bayesian bootstrap; alpha > 0 mixes in T pseudo-observations
drawn from the prior predictive, which is how prior information re-enters.
"""
import time

import torch

from .ace import PerEventCostNet, per_event_labels
from .config import LAPLACE_SCALE
from .flows import ParamTransform
from .priors import Prior

# Theta = the effective prior support. The uniform dims are bounded by the
# logit transform already; the Laplace betas need an explicit box or the
# argmin can run away (NPL replaces the prior by the centering measure, so
# nothing else constrains them). Laplace(0, 0.2) puts 5e-4 outside |b| > 1.5.
BETA_BOUND = 1.5


def dirichlet_weights(n_ev, n_rep, alpha_dp=0.0):
    """Posterior-bootstrap weights, Algorithm 1 line 3, with T = n_ev pseudo
    observations (one per event slot, drawn from the centering measure).

    Returns (w_obs (n_rep, n_ev), w_pseudo (n_rep, n_ev)); w_pseudo is all
    zeros when alpha_dp = 0, in which case w_obs ~ Dir(1,...,1) exactly (the
    Bayesian bootstrap).
    """
    if alpha_dp <= 0:
        w = torch.distributions.Gamma(torch.ones(n_ev), 1.0).sample((n_rep,))
        return w / w.sum(dim=1, keepdim=True), torch.zeros(n_rep, n_ev)
    conc = torch.cat([torch.ones(n_ev),
                      torch.full((n_ev,), alpha_dp / n_ev)]).clamp_min(1e-8)
    w = torch.distributions.Gamma(conc, 1.0).sample((n_rep,))
    w = w / w.sum(dim=1, keepdim=True)
    return w[:, :n_ev].contiguous(), w[:, n_ev:].contiguous()


class MMDPosteriorBootstrap:
    """Batched minimum-MMD posterior bootstrap over the amortised cost."""

    def __init__(self, net: PerEventCostNet, transform: ParamTransform,
                 ctx_obs, prior=None, beta_bound=BETA_BOUND, device=None):
        from .config import resolve_train_device
        self.dev = device or resolve_train_device()
        self.net = net.to(self.dev).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.tr = transform
        self.prior = prior or Prior()
        self.beta_bound = beta_bound
        self.ctx = (ctx_obs[0].to(self.dev), ctx_obs[1].to(self.dev))
        self.n_ev = self.net.n_events

    # -- parameter box ------------------------------------------------------
    def _theta(self, z):
        """Unconstrained z -> theta inside Theta (uniform dims by logit, the
        Laplace dims by a tanh box of half-width beta_bound)."""
        is_unif = self.tr.is_unif.to(z.device)
        lo = self.tr.lo.to(z.device)
        hi = self.tr.hi.to(z.device)
        bounded = lo + torch.sigmoid(z) * (hi - lo)
        free = self.beta_bound * torch.tanh(z)
        return torch.where(is_unif, bounded, free)

    def _z0(self, n, seed):
        torch.manual_seed(seed)
        th = self.prior.sample(n)[:, :self.tr.dim]
        th = th.clone()
        free = ~self.tr.is_unif
        th[:, free] = th[:, free].clamp(-0.98 * self.beta_bound,
                                        0.98 * self.beta_bound)
        z, _ = self.tr.forward(th)
        z[:, free] = torch.atanh(th[:, free] / self.beta_bound)
        return z.to(self.dev)

    def _log_prior(self, theta):
        """log pi(theta) up to a constant -- only used when prior_weight > 0."""
        free = (~self.tr.is_unif).to(theta.device)
        return (-(theta.abs() / LAPLACE_SCALE) * free.float()).sum(dim=1)

    # -- objective ----------------------------------------------------------
    def objective(self, theta, w_obs, w_pseudo=None, pseudo_ctx=None,
                  prior_weight=0.0):
        """Weighted per-event cost, (B,). theta (B, dim); w_obs (B, n_ev)."""
        obj = (self.net.cost_given_ctx(theta, self.ctx) * w_obs).sum(dim=1)
        if pseudo_ctx is not None and w_pseudo is not None:
            obj = obj + (self.net.cost_given_ctx(theta, pseudo_ctx)
                         * w_pseudo).sum(dim=1)
        if prior_weight:
            obj = obj - prior_weight * self._log_prior(theta)
        return obj

    def run(self, n_rep=2000, alpha_dp=0.0, pseudo_tokens=None,
            pseudo_pooled=None, steps=600, lr=0.05, n_restarts=3,
            prior_weight=0.0, seed=0, verbose=True, w_fixed=None):
        """Draw `n_rep` posterior-bootstrap samples.

        pseudo_tokens/pseudo_pooled: (P, E, d) / (P, d_out) contexts from the
        prior predictive, required when alpha_dp > 0. Each replicate is assigned
        one of them uniformly at random.
        w_fixed: (n_rep, n_ev) to override the random weights -- pass uniform
        weights to get the un-randomised minimum-MMD point estimate, which is
        the centre the bootstrap spreads around.
        Returns dict with 'theta' (n_rep, dim), 'obj' (n_rep,), 'w' (n_rep, E).
        """
        torch.manual_seed(seed)
        if w_fixed is not None:
            w_obs = w_fixed
            w_pse = torch.zeros(n_rep, self.n_ev)
            alpha_dp = 0.0
        else:
            w_obs, w_pse = dirichlet_weights(self.n_ev, n_rep, alpha_dp)
        w_obs = w_obs.to(self.dev)
        w_pse = w_pse.to(self.dev)
        p_ctx = None
        if alpha_dp > 0:
            if pseudo_tokens is None:
                raise ValueError("alpha_dp > 0 needs prior-predictive contexts")
            pick = torch.randint(0, pseudo_tokens.shape[0], (n_rep,))
            p_ctx = (pseudo_tokens.to(self.dev)[pick],
                     pseudo_pooled.to(self.dev)[pick])

        best_theta, best_obj = None, None
        for r in range(n_restarts):
            t0 = time.time()
            z = self._z0(n_rep, seed + 1000 * r).requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            for it in range(steps):
                obj = self.objective(self._theta(z), w_obs, w_pse, p_ctx,
                                     prior_weight)
                opt.zero_grad(set_to_none=True)
                obj.sum().backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                theta = self._theta(z)
                obj = self.objective(theta, w_obs, w_pse, p_ctx, prior_weight)
            if best_obj is None:
                best_theta, best_obj = theta, obj
            else:
                take = obj < best_obj
                best_theta = torch.where(take[:, None], theta, best_theta)
                best_obj = torch.where(take, obj, best_obj)
            if verbose:
                print(f"  mmd-pb restart {r}: mean obj {obj.mean():.4f} "
                      f"(best-so-far {best_obj.mean():.4f}) "
                      f"[{time.time()-t0:.1f}s]", flush=True)
        return {"theta": best_theta.detach().cpu(),
                "obj": best_obj.detach().cpu(),
                "w": w_obs.cpu()}


def validate_against_simulator(sim, thetas, w_obs, xo_tr, ev_idx, n_ev, net,
                               ctx, *, kind="mmd", h2=None, n_draws=8,
                               n_check=40, seed=0, subset="All",
                               poly_is_train=None):
    """Check the surrogate the bootstrap optimised against the real thing.

    For `n_check` of the recovered thetas, run the simulator `n_draws` times,
    form the Monte-Carlo weighted score, and correlate it with the amortised
    weighted cost. A high correlation means the argmin the bootstrap found is
    the argmin of the actual scoring rule, not of a regression artefact.
    """
    torch.manual_seed(seed)
    idx = torch.randperm(thetas.shape[0])[:n_check]
    # `run()` hands back CPU tensors while the net itself was moved to the
    # training device in __init__ (Module.to is in-place), so the surrogate
    # call needs everything on the net's device. The simulator does its own
    # theta.to(self.device) and always returns CPU, so it takes `thetas` as-is.
    dev = next(net.parameters()).device
    ctx = (ctx[0].to(dev), ctx[1].to(dev))
    mc, sur = [], []
    for i in idx:
        th = thetas[i][None, :].expand(n_draws, -1)
        out = sim.simulate(th, subset=subset)["poly"]
        if poly_is_train is not None:
            out = out[:, poly_is_train]
        lab = per_event_labels(out[None, ...], xo_tr[None, :], ev_idx, n_ev,
                               kind, h2)[0]                       # (n_ev,)
        mc.append(float((lab * w_obs[i]).sum()))
        with torch.no_grad():
            sur.append(float(net.total_cost(thetas[i][None, :].to(dev), ctx,
                                            w_obs[i].to(dev))[0]))
    mc = torch.tensor(mc)
    sur = torch.tensor(sur)
    r = torch.corrcoef(torch.stack([mc, sur]))[0, 1]
    return {"mc": mc, "surrogate": sur, "r": float(r)}


def bootstrap_diagnostics(theta, param_names):
    """Per-parameter posterior-bootstrap summary (mean, sd, central 90%)."""
    lines = []
    for k, name in enumerate(param_names[:theta.shape[1]]):
        col = theta[:, k]
        q = torch.quantile(col, torch.tensor([0.05, 0.5, 0.95]))
        lines.append(f"  {name:22s} {col.mean():+.3f} (sd {col.std():.3f}) "
                     f"[{q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}]")
    return "\n".join(lines)


def effective_spread(theta):
    """Mean per-dimension posterior sd, a one-number sharpness summary that is
    comparable across methods (all thetas live on the same scale)."""
    return float(theta.std(dim=0).mean())


__all__ = ["MMDPosteriorBootstrap", "dirichlet_weights",
           "validate_against_simulator", "bootstrap_diagnostics",
           "effective_spread", "BETA_BOUND"]
