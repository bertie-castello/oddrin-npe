"""Robust NPE (Ward et al. 2022): spike-and-slab denoising of summaries.

Summaries here: per train event, s_e = [log(total+10), log(top_polygon+10)]
-> s in R^{2E}. The observed y is modelled as a corrupted version of a
"clean" simulator-compatible summary s:

    z_d ~ Bernoulli(rho0)                    (contamination indicator)
    y_d | s_d, z_d=0 ~ N(s_d, spike_sd^2)    (faithful reporting)
    y_d | s_d, z_d=1 ~ Cauchy(s_d, slab_sc)  (contaminated)

with the prior p(s) learned as an unconditional NSF over bank simulations
(all densities on per-dim standardised scale). Denoising posterior
p(s, z | y) is sampled by Gibbs (z) + MALA (s); the robust parameter
posterior is then E_{s|y}[ q_NPE(theta | s) ].
"""
import itertools
import math

import torch

from ..core.flows import NSF, ParamTransform


def build_summaries(poly_x, event_x, poly_event_idx, n_events):
    """(N, P) poly log-morts + (N, E) totals -> (N, E, 2) [total, top-poly]."""
    N = event_x.shape[0]
    top = torch.full((N, n_events), -1e9)
    idx = poly_event_idx[None, :].expand(N, -1)
    top.scatter_reduce_(1, idx, poly_x, reduce="amax", include_self=True)
    return torch.stack([event_x, top], dim=-1)


class MarginalFlow(NSF):
    """Unconditional NSF over standardised summaries."""

    def __init__(self, dim, n_layers=8, n_bins=8, hidden=256, tail_bound=6.0,
                 min_bin_width=0.0, min_bin_height=0.0,
                 linear_tail_derivatives=False, spline_parameter_bound=None,
                 empirical_marginals=False, marginal_knots=257,
                 base_whitening=False):
        super().__init__(dim=dim, ctx_dim=0, n_layers=n_layers, n_bins=n_bins,
                         hidden=hidden, tail_bound=tail_bound,
                         transform=ParamTransform(dim, {}),
                         min_bin_width=min_bin_width,
                         min_bin_height=min_bin_height,
                         linear_tail_derivatives=linear_tail_derivatives,
                         spline_parameter_bound=spline_parameter_bound)
        self.empirical_marginals = bool(empirical_marginals)
        self.base_whitening = bool(base_whitening)
        self.marginal_knots = int(marginal_knots)
        if self.marginal_knots < 3:
            raise ValueError("marginal_knots must be at least 3")
        # Fixed shapes make empirical-transform checkpoints loadable with
        # strict state_dict semantics. They are identity-like placeholders
        # until `fit_marginal_transform` is called.
        z = torch.linspace(-4.0, 4.0, self.marginal_knots)
        self.register_buffer("marginal_x_knots",
                             z[:, None].expand(-1, dim).clone())
        self.register_buffer("marginal_z_knots", z.clone())
        self.register_buffer("marginal_fitted", torch.tensor(False))
        self.register_buffer("base_whitening_mean", torch.zeros(dim))
        self.register_buffer("base_whitening_chol", torch.eye(dim))
        self.register_buffer("base_whitening_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit_marginal_transform(self, s):
        """Fit a monotone empirical-CDF -> Gaussian transform per coordinate.

        The end knots are the training minimum/maximum but receive the finite
        normal scores expected for the extreme order statistics. Values beyond
        them extrapolate with the adjacent positive slope, so both directions
        retain full real support and an exact Jacobian.
        """
        if not self.empirical_marginals:
            return
        n = len(s)
        q = torch.linspace(0.0, 1.0, self.marginal_knots,
                           dtype=s.dtype, device=s.device)
        xk = torch.quantile(s, q, dim=0)
        # Float32 dequantised logs can very rarely collapse adjacent empirical
        # quantiles. Enforce strict monotonicity at a negligible 1e-6 scale.
        for k in range(1, self.marginal_knots):
            xk[k] = torch.maximum(xk[k], xk[k - 1] + 1e-6)
        p = q.clone()
        p[0] = 0.5 / max(n, 1)
        p[-1] = 1.0 - 0.5 / max(n, 1)
        zk = math.sqrt(2.0) * torch.erfinv(2 * p - 1)
        self.marginal_x_knots.copy_(xk)
        self.marginal_z_knots.copy_(zk)
        self.marginal_fitted.fill_(True)

    def _marginal_forward(self, s):
        """Summary coordinates -> empirical Gaussian scores and log Jacobian."""
        if not self.empirical_marginals:
            return s, torch.zeros(s.shape[0], dtype=s.dtype, device=s.device)
        xk = self.marginal_x_knots.T.contiguous()       # (D, K)
        values = s.T.contiguous()                       # (D, B)
        idx = (torch.searchsorted(xk, values) - 1).clamp(
            0, self.marginal_knots - 2)
        x0 = xk.gather(1, idx)
        x1 = xk.gather(1, idx + 1)
        z0 = self.marginal_z_knots[idx]
        z1 = self.marginal_z_knots[idx + 1]
        slope = (z1 - z0) / (x1 - x0).clamp_min(1e-8)
        transformed = z0 + (values - x0) * slope
        logdet = torch.log(slope.clamp_min(1e-12)).sum(0)
        return transformed.T, logdet

    def _marginal_inverse(self, z):
        """Empirical Gaussian scores -> summary coordinates."""
        if not self.empirical_marginals:
            return z
        values = z.T.contiguous()                       # (D, B)
        idx = (torch.searchsorted(self.marginal_z_knots, values) - 1).clamp(
            0, self.marginal_knots - 2)
        xk = self.marginal_x_knots.T.contiguous()
        x0 = xk.gather(1, idx)
        x1 = xk.gather(1, idx + 1)
        z0 = self.marginal_z_knots[idx]
        z1 = self.marginal_z_knots[idx + 1]
        slope = (x1 - x0) / (z1 - z0).clamp_min(1e-8)
        return (x0 + (values - z0) * slope).T

    def set_standardisation(self, s):
        transformed, _ = self._marginal_forward(s)
        super().set_standardisation(transformed)

    @torch.no_grad()
    def fit_base_whitening(self, s, batch=2048, eigen_min=1e-4,
                           eigen_max=100.0):
        """Fit a final affine whitening layer to the neural flow's raw base.

        Coupling flows can leave a global mean/covariance residual even when
        their nonlinear likelihood is good. Composing with this learned affine
        map is still one exact normalizing flow: its determinant is included in
        `log_prob_s`, and sampling applies the inverse Cholesky map first.
        """
        if not self.base_whitening:
            return
        dev = next(self.parameters()).device
        total = torch.zeros(self.dim, device=dev)
        cross = torch.zeros(self.dim, self.dim, device=dev)
        n = 0
        for k0 in range(0, len(s), batch):
            sb = s[k0:k0 + batch].to(dev)
            transformed, _ = self._marginal_forward(sb)
            raw = super().to_base(
                transformed, torch.zeros(len(sb), 0, device=dev))
            total += raw.sum(0)
            cross += raw.T @ raw
            n += len(raw)
        mean = total / max(n, 1)
        covariance = ((cross - n * torch.outer(mean, mean))
                      / max(n - 1, 1))
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = eigenvalues.clamp(eigen_min, eigen_max)
        covariance = ((eigenvectors * eigenvalues[None, :])
                      @ eigenvectors.T)
        covariance = 0.5 * (covariance + covariance.T)
        self.base_whitening_mean.copy_(mean)
        self.base_whitening_chol.copy_(torch.linalg.cholesky(covariance))
        self.base_whitening_fitted.fill_(True)

    def _whiten_raw_base(self, raw):
        if not self.base_whitening:
            return raw
        return torch.linalg.solve_triangular(
            self.base_whitening_chol,
            (raw - self.base_whitening_mean).T, upper=False).T

    def _unwhiten_base(self, u):
        if not self.base_whitening:
            return u
        return self.base_whitening_mean + u @ self.base_whitening_chol.T

    def log_prob_s(self, s):
        transformed, logdet = self._marginal_forward(s)
        if not self.base_whitening:
            return (self.log_prob(transformed,
                                  torch.zeros(s.shape[0], 0, device=s.device))
                    + logdet)
        # Expand NSF.log_prob so the final affine base transform and its
        # determinant are part of the exact density.
        z, ladj_t = self.transform.forward(transformed)
        z = (z - self.z_mean) / self.z_std
        ladj = logdet + ladj_t - torch.log(self.z_std).sum()
        ctx = torch.zeros(len(s), 0, device=s.device)
        for layer in self.layers:
            z, ld = layer(z, ctx)
            ladj = ladj + ld
        u = self._whiten_raw_base(z)
        ladj = ladj - torch.log(torch.diagonal(
            self.base_whitening_chol)).sum()
        base = -0.5 * (u.square() + math.log(2 * math.pi)).sum(1)
        return base + ladj

    def sample_s(self, n):
        dev = next(self.parameters()).device
        return self.push(torch.randn(n, self.dim, device=dev))

    @torch.no_grad()
    def push(self, u):
        """Base-space points u (n, D) -> summary space (exact flow samples
        when u ~ N(0, I))."""
        return self.push_grad(u)

    def push_grad(self, u):
        """Differentiable `push`. Needed by the base-space HMC sampler, which
        has to backpropagate through the flow to get d log p / d u."""
        raw = self._unwhiten_base(u)
        ctx = torch.zeros(0, device=u.device)
        transformed = self.push_base_grad(raw, ctx)
        return self._marginal_inverse(transformed)

    def to_base_s(self, s):
        """Summary space -> base space; inverse of `push`."""
        transformed, _ = self._marginal_forward(s)
        raw = self.to_base(transformed,
                           torch.zeros(s.shape[0], 0, device=s.device))
        return self._whiten_raw_base(raw)


def train_marginal_flow(flow, s, *, epochs=150, batch=512,
                        val_batch=2048, lr=5e-4, patience=12, seed=0,
                        verbose=True, hist_out=None):
    """s: (N, D) standardised summaries.

    `hist_out`, when a list is passed, is filled with the per-epoch held-out
    -log p(s). That trajectory is the bounded-vs-unbounded diagnostic: a
    converged flow plateaus, a flow fitted to atoms keeps descending and its
    stopping point is set by the patience counter rather than by the data.
    """
    import copy
    import time

    from ..core.config import resolve_train_device
    dev = resolve_train_device()          # CUDA > MPS > CPU
    flow.to(dev)
    n = s.shape[0]
    if n < 10:
        raise ValueError(f"need at least 10 simulations, got {n}")
    if val_batch < 1:
        raise ValueError(f"val_batch must be positive, got {val_batch}")
    n_val = int(0.1 * n)
    # Keep the split and epoch shuffles on a dedicated CPU generator. This
    # makes an interrupted/restarted pod run reproducible without resetting the
    # process-wide RNG used by the simulator or the NPE.
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    s = s.to(dev)
    flow.fit_marginal_transform(s[tr_idx.to(dev)])
    flow.set_standardisation(s[tr_idx.to(dev)])
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad = torch.inf, None, 0
    for ep in range(epochs):
        epoch_started = time.perf_counter()
        idx = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
        for k in range(0, len(idx), batch):
            b = idx[k: k + batch].to(dev)
            loss = -flow.log_prob_s(s[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
        # A direct-count flow is high-dimensional (currently D=612).  Passing
        # the full validation split through all coupling networks at once
        # creates unnecessarily large intermediate tensors even with no
        # gradient graph.  This computes the same mean NLL in bounded chunks.
        val_nll_sum = 0.0
        with torch.no_grad():
            for k in range(0, len(val_idx), val_batch):
                b = val_idx[k: k + val_batch].to(dev)
                val_nll_sum += float((-flow.log_prob_s(s[b])).sum().item())
        vl = val_nll_sum / len(val_idx)
        if hist_out is not None:
            hist_out.append(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = copy.deepcopy(flow.state_dict())
        else:
            bad += 1
        if verbose and (ep == 0 or (ep + 1) % 10 == 0):
            epoch_seconds = time.perf_counter() - epoch_started
            print(f"marginal flow epoch {ep + 1}/{epochs}: val {vl:.3f} "
                  f"(best {best:.3f}, {epoch_seconds:.1f}s)", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        flow.load_state_dict(best_state)
    flow.fit_base_whitening(s[tr_idx.to(dev)])
    flow.cpu().eval()
    return best


class SpikeSlabDenoiser:
    """Marginalised spike/slab RNPE sampler for p(s | y).

    The production path alternates base-space HMC with exact conditional i-SIR
    updates at coordinate and coherent event-block scales.  Indicator
    probabilities are Rao--Blackwellised from the retained continuous states.
    Historical Gibbs/MALA and pCN methods remain below only for reproducibility
    of the failed-attempt diagnosis.
    """

    def __init__(self, flow: MarginalFlow, y: torch.Tensor, rho0=0.1,
                 spike_sd=0.05, slab_scale=1.0):
        self.flow = flow
        self.y = y                    # (D,) standardised observed summaries
        self.rho0 = rho0
        self.spike_sd = spike_sd
        self.slab_scale = slab_scale

    def _log_lik(self, s, z, spike_sd):
        """log p(y | s, z) summed over dims; s (D,), z (D,) bool."""
        r = self.y - s
        log_spike = -0.5 * (r / spike_sd) ** 2 - math.log(spike_sd) \
            - 0.5 * math.log(2 * math.pi)
        log_slab = -torch.log1p((r / self.slab_scale) ** 2) \
            - math.log(math.pi * self.slab_scale)
        return torch.where(z, log_slab, log_spike).sum()

    def _log_lik_terms(self, s, spike_sd):
        """Per-dim weighted component log-densities log[(1-rho0) N] and
        log[rho0 Cauchy]. s is (..., D); returns two tensors of that shape."""
        r = self.y - s
        log_spike = -0.5 * (r / spike_sd) ** 2 - math.log(spike_sd) \
            - 0.5 * math.log(2 * math.pi) + math.log1p(-self.rho0)
        log_slab = -torch.log1p((r / self.slab_scale) ** 2) \
            - math.log(math.pi * self.slab_scale) + math.log(self.rho0)
        return log_spike, log_slab

    def log_lik_marginal(self, s, spike_sd):
        """log p(y | s) with the indicators summed out analytically.

        The spike-and-slab is a per-dim two-component mixture, so z can be
        marginalised exactly by a logsumexp -- no discrete sampling needed.
        This is what makes gradient-based sampling of s viable: conditioning on
        a hard z (as the Gibbs+pCN scheme does) makes the target piecewise, and
        a global proposal then has to break many spike-matched dims at once to
        move between assignments.

        It does NOT make the target unimodal, and it is worth being precise
        about that, because it is the difference between the two fixes this
        sampler needs. p(s_d | y) keeps a mode at s_d = y_d (faithful) and a
        second one out under the prior (contaminated), separated by a barrier of
        width ~spike_sd. Marginalisation smooths the target enough for
        gradients to exist; crossing the barrier is `_mode_flip`'s job.

        s (..., D) -> (...).
        """
        a, b = self._log_lik_terms(s, spike_sd)
        return torch.logaddexp(a, b).sum(-1)

    def z_prob_given_s(self, s, spike_sd):
        """P(z_d = 1 | s, y) -- the Rao-Blackwellised flag probability."""
        a, b = self._log_lik_terms(s, spike_sd)
        return torch.sigmoid(b - a)

    def _gibbs_z(self, s, spike_sd):
        p1 = self.z_prob_given_s(s, spike_sd)
        return torch.rand_like(p1) < p1, p1

    def _log_target(self, s, z, spike_sd):
        return self.flow.log_prob_s(s[None, :])[0] + self._log_lik(s, z, spike_sd)

    def run(self, n_iter=4000, burn=1500, thin=10, step=0.05, seed=0,
            spike_sd_init=0.5, verbose=True):
        """Returns dict with samples of s (standardised) and z-probabilities.

        Initialises s from the marginal flow (NOT at y: residuals of zero lock
        all indicators to 'faithful' and the spike creates an impassable
        barrier) and anneals the spike sd from `spike_sd_init` down to
        self.spike_sd across burn-in so s can cross between modes early.
        """
        torch.manual_seed(seed)
        s = self.flow.sample_s(1)[0]
        samples, zprob_acc, n_acc = [], torch.zeros_like(self.y), 0
        accepted, tried = 0, 0

        def sd_at(it):
            f = min(it / max(burn, 1), 1.0)
            return float(spike_sd_init * (self.spike_sd / spike_sd_init) ** f)

        spike = sd_at(0)
        z, _ = self._gibbs_z(s, spike)
        log_p, grad = self._logp_grad(s, z, spike)
        for it in range(n_iter):
            spike = sd_at(it)
            z, p1 = self._gibbs_z(s, spike)
            log_p, grad = self._logp_grad(s, z, spike)
            # MALA proposal
            prop = s + 0.5 * step ** 2 * grad + step * torch.randn_like(s)
            log_p_prop, grad_prop = self._logp_grad(prop, z, spike)
            fwd = -((prop - s - 0.5 * step ** 2 * grad) ** 2).sum() / (2 * step ** 2)
            rev = -((s - prop - 0.5 * step ** 2 * grad_prop) ** 2).sum() / (2 * step ** 2)
            log_alpha = log_p_prop - log_p + rev - fwd
            tried += 1
            if torch.log(torch.rand(())) < log_alpha:
                s, log_p, grad = prop, log_p_prop, grad_prop
                accepted += 1
            # adapt step towards ~0.57 acceptance during burn-in
            if it < burn and tried % 50 == 0:
                rate = accepted / tried
                step *= math.exp(0.3 * (rate - 0.57))
                accepted, tried = 0, 0
            if it >= burn and it % thin == 0:
                samples.append(s.clone())
                _, p1_cur = self._gibbs_z(s, spike)
                zprob_acc += p1_cur
                n_acc += 1
            if verbose and it % 500 == 0:
                print(f"denoise iter {it}: logp {log_p:.1f}, step {step:.4f}, "
                      f"n_flag {int(z.sum())}", flush=True)
        return {"s": torch.stack(samples), "z_prob": zprob_acc / max(n_acc, 1),
                "step": step}

    def _logp_grad(self, s, z, spike_sd):
        s = s.detach().requires_grad_(True)
        lp = self._log_target(s, z, spike_sd)
        (g,) = torch.autograd.grad(lp, s)
        return lp.detach(), g.detach()

    @torch.no_grad()
    def run_pcn(self, n_iter=8000, burn=3000, thin=10, beta=0.2, seed=0,
                spike_sd_init=0.5, verbose=True):
        """Preconditioned Crank-Nicolson in the flow's BASE space.

        s = T(u) with u ~ N(0, I) exactly under the marginal flow, so the pCN
        proposal u' = sqrt(1-b^2) u + b xi is prior-reversible and the M-H
        ratio involves only the spike/slab likelihood. Gradient-free, global
        moves -- fixes the frozen-MALA pathology in high dimension.
        """
        torch.manual_seed(seed)
        u = torch.randn_like(self.y)
        s = self.flow.push(u[None, :])[0]

        def sd_at(it):
            f = min(it / max(burn, 1), 1.0)
            return float(spike_sd_init * (self.spike_sd / spike_sd_init) ** f)

        samples, zprob_acc, n_acc = [], torch.zeros_like(self.y), 0
        accepted, tried = 0, 0
        for it in range(n_iter):
            spike = sd_at(it)
            z, _ = self._gibbs_z(s, spike)
            log_l = self._log_lik(s, z, spike)
            u_prop = math.sqrt(1 - beta ** 2) * u + beta * torch.randn_like(u)
            s_prop = self.flow.push(u_prop[None, :])[0]
            log_l_prop = self._log_lik(s_prop, z, spike)
            tried += 1
            if torch.log(torch.rand(())) < log_l_prop - log_l:
                u, s = u_prop, s_prop
                accepted += 1
            if it < burn and tried % 100 == 0:
                rate = accepted / tried
                beta = min(0.9, max(1e-3, beta * math.exp(0.5 * (rate - 0.25))))
                accepted, tried = 0, 0
            if it >= burn and it % thin == 0:
                samples.append(s.clone())
                _, p1_cur = self._gibbs_z(s, spike)
                zprob_acc += p1_cur
                n_acc += 1
            if verbose and it % 1000 == 0:
                print(f"pcn iter {it}: loglik {log_l:.1f}, beta {beta:.3f}, "
                      f"n_flag {int(z.sum())}", flush=True)
        return {"s": torch.stack(samples), "z_prob": zprob_acc / max(n_acc, 1),
                "beta": beta}

    # ------------------------------------------------------------------
    # Base-space HMC (the sampler pCN should have been)
    # ------------------------------------------------------------------

    def _u_logp_grad(self, u, spike_sd):
        """log pi(u) and its gradient, where s = T(u).

        No Jacobian term appears: T pushes N(0, I) forward to exactly the flow
        prior p(s), so the posterior density IN BASE SPACE is simply
        N(u; 0, I) * p(y | T(u)). Same cancellation pCN exploits.

        The prior contributes an identity Hessian, but that is NOT enough to
        make an identity mass matrix right: the spike has sd 0.05 against a
        prior sd of 1, so a dim the data pins down is ~20x tighter than a dim
        the slab leaves to the prior, and one global step size cannot serve
        both (measured: 13 divergences and ESS 38 before mass adaptation was
        added). Hence the diagonal mass adaptation in `run_hmc`.
        """
        u = u.detach().requires_grad_(True)
        s = self.flow.push_grad(u)
        lp = -0.5 * (u ** 2).sum(-1) + self.log_lik_marginal(s, spike_sd)
        (g,) = torch.autograd.grad(lp.sum(), u)
        return lp.detach(), g.detach(), s.detach()

    def _flip_logq(self, v, blk, spike_sd, slab_corr=None,
                   slab_mean=None, slab_sd=None,
                   spike_mean=None, spike_proposal_sd=None):
        """log q of the mode-jump proposal at values v (chains, k).

        With ``slab_corr`` and a two-coordinate block, q is an equal mixture
        over the four spike/slab assignments.  Its slab component preserves an
        empirical correlation: a mixed assignment uses the corresponding
        Gaussian conditional and the all-slab assignment a bivariate normal.
        This is useful for direct counts, where an event total and its polygon
        count can be almost collinear.  The exact flow density remains in the
        MH ratio, so this affects efficiency only, not the invariant target.
        """
        if spike_mean is not None:
            if v.shape[-1] != 1 or spike_proposal_sd is None:
                raise ValueError("conditional spike proposal requires a "
                                 "one-coordinate block and its scale")
            mean = torch.as_tensor(spike_mean, dtype=v.dtype, device=v.device)
            sd = torch.as_tensor(spike_proposal_sd, dtype=v.dtype,
                                 device=v.device)
            while mean.ndim < v.ndim - 1:
                mean = mean.unsqueeze(-1)
            a = (-0.5 * ((v[..., 0] - mean) / sd) ** 2 - torch.log(sd)
                 - 0.5 * math.log(2 * math.pi)).unsqueeze(-1)
        else:
            a = (-0.5 * ((v - self.y[blk][None, :]) / spike_sd) ** 2
                 - math.log(spike_sd) - 0.5 * math.log(2 * math.pi))
        if slab_mean is not None:
            if v.shape[-1] != 1 or slab_sd is None:
                raise ValueError("conditional slab proposal requires a "
                                 "one-coordinate block and its scale")
            mean = torch.as_tensor(slab_mean, dtype=v.dtype, device=v.device)
            sd = torch.as_tensor(slab_sd, dtype=v.dtype, device=v.device)
            # The candidate axis, when present, sits immediately before the
            # singleton block axis.  Add singleton axes until broadcasting
            # lines the chain-specific conditional mean up with it.
            while mean.ndim < v.ndim - 1:
                mean = mean.unsqueeze(-1)
            b = (-0.5 * ((v[..., 0] - mean) / sd) ** 2 - torch.log(sd)
                 - 0.5 * math.log(2 * math.pi)).unsqueeze(-1)
        else:
            b = -0.5 * v ** 2 - 0.5 * math.log(2 * math.pi)
        if slab_corr is not None and v.shape[1] == 2:
            r = torch.as_tensor(slab_corr, dtype=v.dtype, device=v.device) \
                .clamp(-0.995, 0.995)
            one_minus = (1 - r * r).clamp_min(1e-6)
            log_sd = 0.5 * torch.log(one_minus)
            normal_const = 0.5 * math.log(2 * math.pi)
            # q(spike 0, slab 1): the slab coordinate is proposed from the
            # Gaussian conditional implied by the empirical correlation.
            c01 = (a[:, 0] - 0.5 * (v[:, 1] - r * v[:, 0]) ** 2 / one_minus
                   - log_sd - normal_const)
            c10 = (a[:, 1] - 0.5 * (v[:, 0] - r * v[:, 1]) ** 2 / one_minus
                   - log_sd - normal_const)
            c00 = a.sum(-1)
            c11 = (-math.log(2 * math.pi) - log_sd
                   - 0.5 * (v[:, 0] ** 2 - 2 * r * v[:, 0] * v[:, 1]
                            + v[:, 1] ** 2) / one_minus)
            return (torch.logsumexp(torch.stack([c00, c01, c10, c11], -1), -1)
                    - math.log(4.0))
        return (torch.logaddexp(a, b) - math.log(2.0)).sum(-1)

    @torch.no_grad()
    def _mode_flip(self, s, log_pri, log_lik, spike_sd, gen, cpu_gen, dev,
                   n_flip, flip_block, flip_partner=None, flip_corr=None,
                   flip_candidates=1, flip_precision=None):
        """Exact independence-MH/i-SIR sweeps between the two modes.

        Works in SUMMARY space, where the modes are: the target there is
        p(s) L(y | s), which is the same distribution the base-space HMC kernel
        samples, just in different coordinates -- so alternating the two kernels
        is valid and each gets the coordinates it is good at.

        The proposal for a coordinate is an even mixture of the two modes,
        N(y_d, spike_sd^2) and N(0, 1) -- the latter is the right slab proposal
        because the summaries are standardised, so the bank marginal of every
        dim is mean 0, sd 1 by construction. Being an independence proposal it
        can jump either way, which a random walk of any step size cannot.

        ``flip_candidates=1`` uses independence Metropolis. Larger values use
        conditional importance resampling with the current state included.

        ``flip_partner`` optionally replaces the random blocks with explicit
        coordinate pairs and ``flip_corr`` gives a Gaussian slab correlation
        for each anchor. The proposal density, including all four spike/slab
        assignments, is evaluated exactly in `_flip_logq`.

        Alternatively, ``flip_precision`` supplies a Gaussian approximation
        to the full prior precision.  For one-coordinate blocks the slab is
        then proposed from q(s_i | s_-i), rather than independently from
        N(0,1).  This is often much more plausible for a polygon constrained
        by its event total and sibling polygons.  It remains only a proposal:
        i-SIR uses the exact learned-flow target divided by this q, so the
        Gaussian approximation cannot bias the invariant distribution.
        """
        D = s.shape[1]
        # ONE permutation per call, drawn on the HOST: torch.randperm on CUDA
        # is a sort, and calling it n_flip times per iteration made index
        # generation cost more than the flow evaluation it feeds. The default
        # path slices disjoint blocks; the paired path uses non-repeating
        # anchors (partners may recur by design).
        order = torch.randperm(D, generator=cpu_gen)
        n_acc = torch.zeros((), device=dev)
        n_select = torch.zeros(D, device=dev)
        # Keep coordinate-resolved counts.  A single global rate hid the
        # production failure in which proposals switched easy coordinates but
        # almost never crossed the modes of one large, tightly coupled event.
        n_switch = torch.zeros(D, device=dev)
        n_coordinate_attempts = torch.zeros(D, device=dev)
        for k in range(n_flip):
            corr = None
            if flip_partner is not None and D > 1:
                anchor = int(order[k % D])
                partner = int(flip_partner[anchor])
                # A value of -1 explicitly requests a one-coordinate jump.
                # This is needed after dropping a duplicated event total: its
                # sole polygon remains scientifically meaningful, but there is
                # no second independent coordinate to pair it with.
                members = [anchor] if partner < 0 else [anchor, partner]
                blk = torch.tensor(members, dtype=torch.long, device=dev)
                if flip_corr is not None:
                    corr = (None if partner < 0 else flip_corr[anchor])
            else:
                lo = (k * flip_block) % D
                blk = order[lo: lo + flip_block].to(dev)
                if blk.numel() == 0:             # wrapped exactly onto the end
                    blk = order[:flip_block].to(dev)
            cur = s[:, blk]
            cur_resp = self.z_prob_given_s(s, spike_sd)[:, blk] > 0.5
            conditional_mean = conditional_sd = None
            spike_conditional_mean = spike_conditional_sd = None
            if flip_precision is not None:
                if blk.numel() != 1:
                    raise ValueError("full-conditional mode proposals currently "
                                     "require one-coordinate blocks")
                i = int(blk[0])
                pii = flip_precision[i, i]
                # Gaussian approximation to p(s_i | s_-i), expressed through
                # its precision matrix.  This is only a PROPOSAL; the exact
                # learned-flow density below supplies the correction.  Unlike
                # N(0,1), it preserves the event-level relationship with every
                # untouched total/polygon coordinate and therefore proposes
                # plausible values in the slab basin.
                conditional_mean = -(
                    s @ flip_precision[:, i] - s[:, i] * pii) / pii
                conditional_sd = pii.rsqrt()
                # When the coordinate is in its faithful/spike component, the
                # clean prior still couples it to every untouched coordinate.
                # N(y_i, spike_sd^2) ignores that coupling and can give all
                # candidates negligible exact target/q weight in a nearly
                # duplicated total/polygon pair.  Multiplying the Gaussian
                # prior conditional by the spike likelihood gives another
                # normal proposal which is both normalised and much closer to
                # the conditional target.  The learned flow still supplies
                # the exact correction, so the Gaussian approximation cannot
                # change the invariant distribution.
                tau = spike_sd ** -2
                spike_precision = pii + tau
                spike_conditional_mean = (
                    pii * conditional_mean + tau * self.y[i]
                ) / spike_precision
                spike_conditional_sd = spike_precision.rsqrt()
            n_try = max(1, int(flip_candidates) - 1)
            shape = ((s.shape[0], blk.numel()) if flip_candidates == 1
                     else (s.shape[0], n_try, blk.numel()))
            spike_noise = torch.randn(shape, generator=gen, device=dev)
            if spike_conditional_mean is not None:
                mean = spike_conditional_mean
                while mean.ndim < len(shape) - 1:
                    mean = mean.unsqueeze(-1)
                spike_draw = (mean.unsqueeze(-1)
                              + spike_conditional_sd * spike_noise)
            else:
                spike_draw = self.y[blk][None, :] + spike_sd * spike_noise
            if corr is not None and blk.numel() == 2:
                r = corr.clamp(-0.995, 0.995)
                sd = (1 - r * r).clamp_min(1e-6).sqrt()
                eps = torch.randn(shape, generator=gen, device=dev)
                joint = torch.stack([eps[..., 0],
                                     r * eps[..., 0] + sd * eps[..., 1]], -1)
                component_shape = ((s.shape[0],) if flip_candidates == 1
                                   else (s.shape[0], n_try))
                component = torch.randint(4, component_shape, generator=gen,
                                          device=dev)
                slab_draw = joint.clone()
                # Mixed components use the conditional prior approximation
                # given the coordinate drawn from its spike.
                m01 = component == 1
                m10 = component == 2
                slab_draw[..., 1] = torch.where(
                    m01, r * spike_draw[..., 0] + sd * eps[..., 1],
                    slab_draw[..., 1])
                slab_draw[..., 0] = torch.where(
                    m10, r * spike_draw[..., 1] + sd * eps[..., 0],
                    slab_draw[..., 0])
                pick = torch.stack([component <= 1,
                                    (component == 0) | (component == 2)], -1)
            else:
                slab_draw = torch.randn(shape, generator=gen, device=dev)
                if conditional_mean is not None:
                    mean = conditional_mean
                    while mean.ndim < slab_draw.ndim - 1:
                        mean = mean.unsqueeze(-1)
                    slab_draw = (mean.unsqueeze(-1)
                                 + conditional_sd * slab_draw)
                pick = torch.rand(shape, generator=gen, device=dev) < 0.5
            proposed_values = torch.where(pick, spike_draw, slab_draw)

            if flip_candidates == 1:
                # Historical one-candidate independence Metropolis kernel.
                s_prop = s.clone()
                s_prop[:, blk] = proposed_values
                lp_prop = self.flow.log_prob_s(s_prop)
                ll_prop = self.log_lik_marginal(s_prop, spike_sd)
                log_a = ((lp_prop + ll_prop) - (log_pri + log_lik)
                         + self._flip_logq(
                             cur, blk, spike_sd, corr,
                             conditional_mean, conditional_sd,
                             spike_conditional_mean, spike_conditional_sd)
                         - self._flip_logq(
                             s_prop[:, blk], blk, spike_sd, corr,
                             conditional_mean, conditional_sd,
                             spike_conditional_mean, spike_conditional_sd))
                log_a = torch.where(torch.isfinite(log_a), log_a,
                                    torch.full_like(log_a, -torch.inf))
                take = torch.log(torch.rand(s.shape[0], generator=gen,
                                            device=dev)) < log_a
                s = torch.where(take[:, None], s_prop, s)
                log_pri = torch.where(take, lp_prop, log_pri)
                log_lik = torch.where(take, ll_prop, log_lik)
            else:
                # Conditional importance-resampling (i-SIR) kernel. Candidate
                # zero is the current state and the other K-1 are iid q. The
                # categorical weights pi/q define an exact invariant Markov
                # kernel, while giving the learned joint prior several chances
                # to find a slab value compatible with all untouched dims.
                # This directly targets the production failure where accepted
                # one-shot proposals almost always refreshed the same mode.
                C, J = s.shape[0], n_try
                s_prop = s[:, None, :].expand(C, J, D).clone()
                s_prop[:, :, blk] = proposed_values
                flat = s_prop.reshape(C * J, D)
                lp_prop = self.flow.log_prob_s(flat).reshape(C, J)
                ll_prop = self.log_lik_marginal(flat, spike_sd).reshape(C, J)
                logq_prop = self._flip_logq(
                    proposed_values.reshape(C * J, -1), blk, spike_sd, corr,
                    (conditional_mean[:, None].expand(C, J).reshape(-1)
                     if conditional_mean is not None else None),
                    conditional_sd,
                    (spike_conditional_mean[:, None].expand(C, J).reshape(-1)
                     if spike_conditional_mean is not None else None),
                    spike_conditional_sd,
                ).reshape(C, J)
                logq_cur = self._flip_logq(
                    cur, blk, spike_sd, corr,
                    conditional_mean, conditional_sd,
                    spike_conditional_mean, spike_conditional_sd)
                logw = torch.cat([
                    (log_pri + log_lik - logq_cur)[:, None],
                    lp_prop + ll_prop - logq_prop,
                ], dim=1)
                logw = torch.where(torch.isfinite(logw), logw,
                                   torch.full_like(logw, -torch.inf))
                # If every weight underflows/non-finites, retain the current
                # state. Ordinarily subtracting logsumexp makes this stable.
                invalid = ~torch.isfinite(torch.logsumexp(logw, 1))
                logw[invalid, 0] = 0.0
                choice = torch.multinomial(
                    torch.softmax(logw, 1), 1, generator=gen).squeeze(1)
                take = choice > 0
                j = (choice - 1).clamp_min(0)
                ar = torch.arange(C, device=dev)
                selected_s = s_prop[ar, j]
                selected_lp = lp_prop[ar, j]
                selected_ll = ll_prop[ar, j]
                s = torch.where(take[:, None], selected_s, s)
                log_pri = torch.where(take, selected_lp, log_pri)
                log_lik = torch.where(take, selected_ll, log_lik)
            # accumulate ON DEVICE: an int() here would force a device->host
            # sync on every one of the n_flip sweeps of every iteration
            n_acc = n_acc + take.sum()
            n_select.index_add_(
                0, blk, take.sum().to(n_select.dtype).expand(blk.numel()))
            new_resp = self.z_prob_given_s(s, spike_sd)[:, blk] > 0.5
            n_switch.index_add_(
                0, blk, (cur_resp != new_resp).sum(0).to(n_switch.dtype))
            n_coordinate_attempts.index_add_(
                0, blk, torch.full((blk.numel(),), s.shape[0],
                                   dtype=n_coordinate_attempts.dtype,
                                   device=dev))
        return (s, log_pri, log_lik, n_acc, n_select, n_switch,
                n_coordinate_attempts)

    @torch.no_grad()
    def _event_mode_flip(self, s, log_pri, log_lik, spike_sd, gen, cpu_gen,
                         dev, n_sweeps, block_metrics, flip_candidates,
                         block_start=0):
        """Exact i-SIR moves between coherent event-level error modes.

        Direct counts within an event are strongly dependent: a total and its
        polygons can occupy an all-faithful or an event-misspecified basin even
        when changing any one coordinate has negligible target probability.
        For a selected event block B, propose an equal mixture of

          N(y_B, spike_sd^2 I)

        and the regularised Gaussian approximation q_G(s_B | s_-B).  The
        proposal deliberately contains only these two coherent extremes; the
        existing coordinate kernel handles mixed patterns.  When the prepared
        block metric contains assignment masks, each component is instead the
        Gaussian prior conditional multiplied by the spike likelihoods in one
        assignment.  Pair blocks enumerate all four possibilities; modest
        event blocks may enumerate every assignment having at most a chosen
        number of slabs, plus the all-slab assignment.  This preserves prior
        correlation inside faithful coordinates while covering scientifically
        plausible mixed error patterns.  Conditional i-SIR weights every
        candidate by the exact learned-flow target divided by the explicitly
        evaluated mixture proposal, so omitted mixture components affect
        efficiency only, never the invariant target.
        """
        D, C = s.shape[1], s.shape[0]
        n_try = max(1, int(flip_candidates) - 1)
        n_acc = torch.zeros((), device=dev)
        n_select = torch.zeros(D, device=dev)
        n_switch = torch.zeros(D, device=dev)
        n_attempt = torch.zeros(D, device=dev)

        for sweep in range(n_sweeps):
            (blk, precision_bb, precision_chol, logdet_precision,
             full_precision, assignments, assignment_explore,
             assignment_weighting, final_component_geometry) = \
                block_metrics[(block_start + sweep) % len(block_metrics)]
            k = blk.numel()
            cur = s[:, blk]
            cur_resp = self.z_prob_given_s(s, spike_sd)[:, blk] > 0.5

            # P_B,-B s_-B = (s P_:,B) - s_B P_B,B.  Solving P_B,B mu = -eta
            # gives the Gaussian full-conditional mean without materialising
            # a different (D-k)-column matrix for every event.
            rest_linear = (s @ full_precision[:, blk]
                           - cur @ precision_bb)
            conditional_mean = -torch.linalg.solve(
                precision_bb, rest_linear.T).T

            shape = (C, n_try, k)
            noise = torch.randn(shape, generator=gen, device=dev)
            if assignments is not None:
                # True means the corresponding observation uses its narrow
                # Gaussian spike.  Adding that likelihood to the conditional
                # Gaussian prior is conjugate, yielding four normal proposal
                # components with known density and exact samples.
                tau = spike_sd ** -2
                if (final_component_geometry is not None
                        and spike_sd == self.spike_sd):
                    (component_precision, component_chol,
                     component_logdet) = final_component_geometry
                else:
                    component_precision = (
                        precision_bb[None, :, :]
                        + torch.diag_embed(assignments.to(s.dtype) * tau))
                    component_chol = torch.linalg.cholesky(component_precision)
                    component_logdet = 2 * torch.log(
                        torch.diagonal(
                            component_chol, dim1=-2, dim2=-1)).sum(-1)
                canonical = (-rest_linear[:, None, :]
                             + tau * assignments[None, :, :]
                             * self.y[blk][None, None, :])
                component_mean = torch.linalg.solve(
                    component_precision[None, :, :, :],
                    canonical[..., None]).squeeze(-1)
                component_log_weight = None
                if assignment_explore is not None:
                    spike_mask = assignments[None, :, :]
                    if assignment_weighting == "responsibility":
                        # Form a product approximation from responsibilities at
                        # the Gaussian conditional mean.  The result depends
                        # only on s_-B, which is held fixed by this block kernel.
                        reference = s.clone()
                        reference[:, blk] = conditional_mean
                        slab_prob = self.z_prob_given_s(
                            reference, spike_sd)[:, blk]
                        slab_prob = (0.5 * assignment_explore
                                     + (1.0 - assignment_explore) * slab_prob)
                        slab_prob = slab_prob.clamp(1e-6, 1 - 1e-6)
                        component_log_weight = torch.where(
                            spike_mask,
                            torch.log1p(-slab_prob[:, None, :]),
                            torch.log(slab_prob[:, None, :])).sum(-1)
                    elif assignment_weighting == "gaussian_evidence":
                        # A joint, locally balanced approximation.  For each
                        # assignment, integrate the selected Gaussian spike
                        # likelihoods exactly against q_G(s_B | s_-B), then
                        # evaluate the broad Cauchy slab terms at that
                        # component's conditional mean.  Constants common to
                        # all assignments cancel.  Unlike coordinate-wise
                        # responsibilities, this includes the normalising
                        # evidence of the correlated spike constraints, which
                        # is load-bearing for total/polygon alternatives.
                        mask = assignments.to(s.dtype)
                        n_spike = mask.sum(-1)
                        y_block = self.y[blk]
                        spike_y2 = (mask * y_block.square()[None, :]).sum(-1)
                        log_spike_norm = (math.log(spike_sd)
                                          + 0.5 * math.log(2 * math.pi))
                        log_component_evidence = (
                            0.5 * (canonical * component_mean).sum(-1)
                            - 0.5 * component_logdet[None, :]
                            - n_spike[None, :] * log_spike_norm
                            - 0.5 * tau * spike_y2[None, :]
                            + n_spike[None, :] * math.log1p(-self.rho0)
                            + (k - n_spike)[None, :] * math.log(self.rho0))
                        residual = (y_block[None, None, :]
                                    - component_mean) / self.slab_scale
                        log_cauchy = (-torch.log1p(residual.square())
                                      - math.log(math.pi * self.slab_scale))
                        log_component_evidence += torch.where(
                            spike_mask, torch.zeros_like(log_cauchy),
                            log_cauchy).sum(-1)
                        component_log_weight = log_component_evidence
                    else:  # validated by run_hmc before entering the loop
                        raise RuntimeError(
                            f"unknown assignment weighting {assignment_weighting}")
                    component_log_weight -= torch.logsumexp(
                        component_log_weight, -1, keepdim=True)
                    if (assignment_explore
                            and assignment_weighting == "gaussian_evidence"):
                        # A uniform catalogue-level floor preserves meaningful
                        # probability for a jointly surprising assignment.  A
                        # per-coordinate Bernoulli floor decays exponentially
                        # with block width and did not protect the 11-D event.
                        probability = (
                            (1.0 - assignment_explore)
                            * component_log_weight.exp()
                            + assignment_explore / len(assignments))
                        component_log_weight = torch.log(probability)
                    component = torch.multinomial(
                        component_log_weight.exp(), n_try,
                        replacement=True, generator=gen)
                else:
                    component = torch.randint(
                        len(assignments), (C, n_try), generator=gen,
                        device=dev)
                chain = torch.arange(C, device=dev)[:, None]
                selected_mean = component_mean[chain, component]
                selected_chol = component_chol[component]
                component_noise = torch.linalg.solve_triangular(
                    selected_chol.transpose(-1, -2), noise[..., None],
                    upper=True).squeeze(-1)
                proposed_values = selected_mean + component_noise

                def logq(values):
                    # values: (C, J, k), with J=1 for the current state.
                    delta = (values[:, :, None, :]
                             - component_mean[:, None, :, :])
                    quadratic = torch.einsum(
                        "cjmk,mkl,cjml->cjm", delta,
                        component_precision, delta)
                    component_logq = (
                        0.5 * component_logdet[None, None, :]
                        - 0.5 * k * math.log(2 * math.pi)
                        - 0.5 * quadratic)
                    if component_log_weight is None:
                        return (torch.logsumexp(component_logq, -1)
                                - math.log(len(assignments)))
                    return torch.logsumexp(
                        component_logq + component_log_weight[:, None, :], -1)
            else:
                spike_draw = (self.y[blk][None, None, :]
                              + spike_sd * torch.randn(
                                  shape, generator=gen, device=dev))
                slab_noise = torch.linalg.solve_triangular(
                    precision_chol.T,
                    noise.reshape(-1, k).T, upper=True).T.reshape(shape)
                slab_draw = conditional_mean[:, None, :] + slab_noise
                choose_spike = torch.rand(
                    C, n_try, 1, generator=gen, device=dev) < 0.5
                proposed_values = torch.where(
                    choose_spike, spike_draw, slab_draw)

                def logq(values):
                    # values: (C, J, k), with J=1 for the current state.
                    log_spike = (
                        -0.5 * ((values - self.y[blk][None, None, :])
                                / spike_sd).square()
                        - math.log(spike_sd) - 0.5 * math.log(2 * math.pi)
                    ).sum(-1)
                    delta = values - conditional_mean[:, None, :]
                    quadratic = torch.einsum(
                        "cjk,kl,cjl->cj", delta, precision_bb, delta)
                    log_slab = (0.5 * logdet_precision
                                - 0.5 * k * math.log(2 * math.pi)
                                - 0.5 * quadratic)
                    return (torch.logaddexp(log_spike, log_slab)
                            - math.log(2.0))

            s_prop = s[:, None, :].expand(C, n_try, D).clone()
            s_prop[:, :, blk] = proposed_values
            flat = s_prop.reshape(C * n_try, D)
            lp_prop = self.flow.log_prob_s(flat).reshape(C, n_try)
            ll_prop = self.log_lik_marginal(flat, spike_sd).reshape(C, n_try)
            logq_prop = logq(proposed_values)
            logq_cur = logq(cur[:, None, :])[:, 0]
            logw = torch.cat([
                (log_pri + log_lik - logq_cur)[:, None],
                lp_prop + ll_prop - logq_prop,
            ], 1)
            logw = torch.where(torch.isfinite(logw), logw,
                               torch.full_like(logw, -torch.inf))
            invalid = ~torch.isfinite(torch.logsumexp(logw, 1))
            logw[invalid, 0] = 0.0
            choice = torch.multinomial(
                torch.softmax(logw, 1), 1, generator=gen).squeeze(1)
            take = choice > 0
            selected = (choice - 1).clamp_min(0)
            ar = torch.arange(C, device=dev)
            s = torch.where(take[:, None], s_prop[ar, selected], s)
            log_pri = torch.where(take, lp_prop[ar, selected], log_pri)
            log_lik = torch.where(take, ll_prop[ar, selected], log_lik)
            n_acc += take.sum()
            n_select.index_add_(
                0, blk, take.sum().to(n_select.dtype).expand(k))
            new_resp = self.z_prob_given_s(s, spike_sd)[:, blk] > 0.5
            n_switch.index_add_(
                0, blk, (cur_resp != new_resp).sum(0).to(n_switch.dtype))
            n_attempt.index_add_(
                0, blk, torch.full((k,), C, dtype=n_attempt.dtype, device=dev))
        return s, log_pri, log_lik, n_acc, n_select, n_switch, n_attempt

    def run_hmc(self, n_draws=2000, warmup=1000, chains=4, n_leapfrog=24,
                step=0.25, seed=0, spike_sd_init=0.5, anneal_frac=0.4,
                target_accept=0.8, max_energy_err=1000.0, n_mass_windows=3,
                n_flip=24, flip_block=2, flip_partner=None, flip_corr=None,
                flip_candidates=1, flip_precision=None,
                event_flip_sweeps=0, event_flip_candidates=8,
                event_flip_blocks=None, event_assignment_max_slab=0,
                event_assignment_explore=0.1,
                event_assignment_weighting="responsibility",
                pair_flip_sweeps=0, pair_flip_candidates=8,
                pair_flip_blocks=None, pair_assignment_explore=0.1,
                pair_assignment_weighting="uniform",
                mass_matrix="diagonal", dense_shrinkage=0.1,
                dense_eigen_min=1e-5, dense_eigen_max=100.0,
                device=None, verbose=True):
        """Hamiltonian Monte Carlo on u, with z marginalised out.

        Chains are run as a batch (u is (chains, D)) so the flow pushes all of
        them in one forward pass; they are otherwise independent. Step sizes
        are per-chain; the metric may be per-chain or pooled.

        Chains start from independent prior draws rather than near y. That is
        deliberately over-dispersed: R-hat only certifies convergence if the
        chains had to travel to agree, and a prior start is what makes the
        diagnostic able to fail.

        Warmup has three phases, following Stan's windowed adaptation:
          [0, anneal_frac)  spike sd annealed from `spike_sd_init` down to
                            self.spike_sd, step size adapted by dual averaging;
          [anneal_frac, 0.9) mass matrix estimated over `n_mass_windows`
                            successive windows, with dual averaging restarted
                            after each update. `diagonal` preserves the
                            historical per-chain metric; `shared_diagonal`
                            pools within-chain variances; `dense` additionally
                            estimates rotated covariance;
          [0.9, 1)          step size only, on the final mass matrix.
        Each iteration is HMC followed by `n_flip` mode-jump sweeps of
        `flip_block` coordinates (`_mode_flip`). With `flip_candidates=1` this
        is the historical one-candidate independence-MH kernel. Values above
        one use exact conditional importance resampling: the current block and
        K-1 iid proposal blocks are weighted by the full target divided by the
        proposal. This is useful when a one-shot slab proposal is usually
        incompatible with the untouched coordinates of a learned joint flow.

        `flip_block` should stay small because the number of spike/slab
        configurations grows exponentially with block size. Neither a raw
        candidate-selection rate nor `n_flip` alone proves mode switching;
        inspect `flip_switch_rate` and the responsibility R-hat/ESS traces.

        Divergences are counted over the sampling phase only -- during warmup
        they are an expected part of adaptation.

        ``flip_partner`` / ``flip_corr`` are proposal-efficiency hints only.
        Direct-count RNPE uses them to pair polygons with event totals; the
        target weight still evaluates the exact learned-flow density.
        """
        # NOT the flow's own device: `train_marginal_flow` ends with
        # `flow.cpu()`, and a cached flow loads onto CPU, so inheriting from the
        # flow silently ran the whole denoiser on CPU with the GPU idle.
        from ..core.config import resolve_train_device
        dev = torch.device(device) if device is not None \
            else resolve_train_device()
        flow_dev = next(self.flow.parameters()).device
        y_saved = self.y
        self.flow.to(dev)
        self.y = self.y.to(dev)
        D = self.y.shape[0]
        if mass_matrix not in {"diagonal", "shared_diagonal", "dense"}:
            raise ValueError("mass_matrix must be 'diagonal', "
                             "'shared_diagonal', or 'dense'")
        dense_mass = mass_matrix == "dense"
        shared_diagonal_mass = mass_matrix == "shared_diagonal"
        if not 0 <= dense_shrinkage <= 1:
            raise ValueError("dense_shrinkage must lie in [0, 1]")
        if not 0 < dense_eigen_min <= dense_eigen_max:
            raise ValueError("invalid dense mass eigenvalue bounds")
        flip_block = int(min(D, max(1, flip_block)))
        if int(flip_candidates) < 1:
            raise ValueError("flip_candidates must be at least 1")
        flip_candidates = int(flip_candidates)
        if flip_partner is not None:
            # Keep proposal indices on the host: `_mode_flip` is Python control
            # flow, and reading a CUDA scalar for every sweep would serialize
            # the GPU.  -1 denotes a deliberate single-coordinate proposal.
            flip_partner = torch.as_tensor(flip_partner, dtype=torch.long,
                                           device="cpu")
            if flip_partner.shape != (D,):
                raise ValueError(f"flip_partner must have shape ({D},)")
            if bool(((flip_partner < -1) | (flip_partner >= D)).any()):
                raise ValueError("flip_partner contains an invalid coordinate")
            paired = flip_partner >= 0
            if D > 1 and bool((flip_partner[paired]
                               == torch.arange(D)[paired]).any()):
                raise ValueError("flip_partner may not pair a coordinate with itself")
        if flip_corr is not None:
            flip_corr = torch.as_tensor(flip_corr, dtype=self.y.dtype,
                                        device=dev)
            if flip_corr.shape != (D,):
                raise ValueError(f"flip_corr must have shape ({D},)")
        if flip_precision is not None:
            flip_precision = torch.as_tensor(
                flip_precision, dtype=self.y.dtype, device=dev)
            if flip_precision.shape != (D, D):
                raise ValueError(f"flip_precision must have shape ({D}, {D})")
            if flip_partner is not None or flip_block != 1:
                raise ValueError("flip_precision requires unpaired, "
                                 "one-coordinate mode proposals")
            if not torch.isfinite(flip_precision).all():
                raise ValueError("flip_precision contains non-finite values")
        event_flip_sweeps, pair_flip_sweeps = (int(event_flip_sweeps),
                                               int(pair_flip_sweeps))
        event_flip_candidates, pair_flip_candidates = (
            int(event_flip_candidates), int(pair_flip_candidates))
        if (event_flip_sweeps < 0 or pair_flip_sweeps < 0
                or event_flip_candidates < 2 or pair_flip_candidates < 2):
            raise ValueError("block flip sweeps must be non-negative and "
                             "block candidates at least two")
        if not 0 <= event_assignment_explore <= 1:
            raise ValueError("event_assignment_explore must lie in [0, 1]")
        if event_assignment_weighting not in {
                "responsibility", "gaussian_evidence"}:
            raise ValueError("event_assignment_weighting must be "
                             "'responsibility' or 'gaussian_evidence'")
        if not 0 <= pair_assignment_explore <= 1:
            raise ValueError("pair_assignment_explore must lie in [0, 1]")
        if pair_assignment_weighting not in {"uniform", "gaussian_evidence"}:
            raise ValueError("pair_assignment_weighting must be 'uniform' or "
                             "'gaussian_evidence'")

        def prepare_block_metrics(raw_blocks, label, max_slab=0,
                                  assignment_explore=None,
                                  assignment_weighting=None):
            if flip_precision is None or raw_blocks is None:
                raise ValueError(f"{label} mode flips require flip_precision "
                                 f"and {label}_flip_blocks")
            metrics = []
            for raw_block in raw_blocks:
                blk = torch.as_tensor(raw_block, dtype=torch.long, device=dev)
                if blk.ndim != 1 or not len(blk):
                    raise ValueError(f"every {label} flip block must be non-empty")
                if bool(((blk < 0) | (blk >= D)).any()):
                    raise ValueError(f"{label} flip block has an invalid index")
                pbb = flip_precision[blk][:, blk]
                pbb = 0.5 * (pbb + pbb.T)
                pchol = torch.linalg.cholesky(pbb)
                logdet = 2 * torch.log(torch.diagonal(pchol)).sum()
                assignments = None
                final_component_geometry = None
                if max_slab:
                    # True denotes a faithful/spike coordinate.  The prior
                    # favours sparse slab patterns (rho0=0.1 in production),
                    # so modest event blocks cover 0..max_slab slabs and retain
                    # an explicit all-slab escape component.  Every Gaussian
                    # component itself has full support; this is a proposal
                    # catalogue, not a restriction on the posterior state.
                    masks = []
                    for n_slab in range(min(int(max_slab), len(blk)) + 1):
                        for slab in itertools.combinations(range(len(blk)),
                                                           n_slab):
                            mask = [True] * len(blk)
                            for j in slab:
                                mask[j] = False
                            masks.append(mask)
                    if int(max_slab) < len(blk):
                        masks.append([False] * len(blk))
                    # combinations are unique except that all-slab is already
                    # present when max_slab reaches the whole block.
                    assignments = torch.tensor(masks, dtype=torch.bool,
                                               device=dev)
                    # After annealing, every subsequent block update uses the
                    # same production spike scale.  Full assignment catalogues
                    # otherwise repeated thousands of identical batched
                    # Cholesky factorizations (2,048 matrices for the 11-D IDN
                    # event).  Cache only this final geometry; caching each
                    # annealing scale would grow memory without reuse.
                    final_tau = self.spike_sd ** -2
                    final_precision = (
                        pbb[None, :, :]
                        + torch.diag_embed(assignments.to(pbb.dtype)
                                           * final_tau))
                    final_chol = torch.linalg.cholesky(final_precision)
                    final_logdet = 2 * torch.log(torch.diagonal(
                        final_chol, dim1=-2, dim2=-1)).sum(-1)
                    final_component_geometry = (
                        final_precision, final_chol, final_logdet)
                # The shared full precision is included once in each tuple so
                # `_event_mode_flip` need not receive another positional
                # argument through the hot loop.
                metrics.append((blk, pbb, pchol, logdet, flip_precision,
                                assignments, assignment_explore,
                                assignment_weighting,
                                final_component_geometry))
            return metrics

        event_block_metrics = (prepare_block_metrics(
            event_flip_blocks, "event", event_assignment_max_slab,
            event_assignment_explore, event_assignment_weighting)
                               if event_flip_sweeps else [])
        pair_block_metrics = (prepare_block_metrics(
            pair_flip_blocks, "pair", max_slab=2,
            assignment_explore=(pair_assignment_explore
                                if pair_assignment_weighting
                                == "gaussian_evidence" else None),
            assignment_weighting=(pair_assignment_weighting
                                  if pair_assignment_weighting
                                  != "uniform" else None))
                              if pair_flip_sweeps else [])
        # Device-resident RNG. Drawing on CPU and copying cost a host->device
        # transfer per draw -- about five per mode-jump sweep, times n_flip
        # sweeps, every iteration. `cpu_gen` stays on the host for the one draw
        # that is genuinely control flow (the trajectory length), so reading it
        # never forces a sync.
        try:
            gen = torch.Generator(device=dev).manual_seed(seed)
        except (RuntimeError, TypeError):        # device without a generator
            gen = torch.Generator(device="cpu").manual_seed(seed)
        cpu_gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        if event_block_metrics:
            # Randomise the scan order once, then cycle systematically.  A new
            # random subset every iteration left some production events with a
            # single retained attempt while others received fourteen at the
            # same budget.  Every fixed-block kernel is invariant, so a
            # deterministic scan through one random permutation is exact and
            # guarantees uniform coverage.
            event_order = torch.randperm(
                len(event_block_metrics), generator=cpu_gen).tolist()
            event_block_metrics = [event_block_metrics[i] for i in event_order]
        if pair_block_metrics:
            pair_order = torch.randperm(
                len(pair_block_metrics), generator=cpu_gen).tolist()
            pair_block_metrics = [pair_block_metrics[i] for i in pair_order]
        gamma, t0, kappa = 0.05, 10.0, 0.75
        try:
            u = torch.randn(chains, D, generator=gen, device=dev)
            eps = torch.full((chains,), float(step), device=dev)
            # inv_mass is an estimate of posterior Cov(u). The Hamiltonian mass
            # is its inverse. `diagonal` keeps one vector per chain; `dense`
            # uses a shared matrix pooled over chains so rotated narrow
            # directions (e.g. near-duplicate total/polygon observations) can
            # be represented at all.
            if dense_mass:
                inv_mass = torch.eye(D, device=dev)
                inv_mass_chol = torch.eye(D, device=dev)
            elif shared_diagonal_mass:
                inv_mass = torch.ones(D, device=dev)
                inv_mass_chol = None
            else:
                inv_mass = torch.ones(chains, D, device=dev)
                inv_mass_chol = None

            anneal_end = max(1, int(anneal_frac * warmup))
            mass_end = max(anneal_end + 1, int(0.9 * warmup))
            edges = set()
            if warmup > 0 and n_mass_windows > 0:
                span = mass_end - anneal_end
                edges = {anneal_end + max(1, round(span * (k + 1)
                                                   / n_mass_windows))
                         for k in range(n_mass_windows)}

            def sd_at(it):
                f = min(it / anneal_end, 1.0)
                return float(spike_sd_init * (self.spike_sd / spike_sd_init) ** f)

            mu = torch.log(10 * eps)
            log_eps_bar = torch.zeros(chains, device=dev)
            h_bar = torch.zeros(chains, device=dev)
            da_t = 0

            spike = sd_at(0)
            lp, grad, s_cur = self._u_logp_grad(u, spike)
            draws, ll_trace, win = [], [], []
            leapfrog_sum, leapfrog_n = 0, 0
            n_div = torch.zeros(chains, device=dev)
            acc_sum, acc_n = torch.zeros(chains, device=dev), 0
            flip_acc, flip_n = torch.zeros((), device=dev), 0
            flip_select = torch.zeros(D, device=dev)
            flip_switch = torch.zeros(D, device=dev)
            flip_coordinate_n = torch.zeros(D, device=dev)
            hmc_switch = torch.zeros(D, device=dev)
            hmc_coordinate_n = torch.zeros(D, device=dev)
            event_acc, event_n = torch.zeros((), device=dev), 0
            event_select = torch.zeros(D, device=dev)
            event_switch = torch.zeros(D, device=dev)
            event_coordinate_n = torch.zeros(D, device=dev)
            pair_acc, pair_n = torch.zeros((), device=dev), 0
            pair_select = torch.zeros(D, device=dev)
            pair_switch = torch.zeros(D, device=dev)
            pair_coordinate_n = torch.zeros(D, device=dev)

            for it in range(warmup + n_draws):
                new_spike = sd_at(it) if it < anneal_end else self.spike_sd
                if new_spike != spike:
                    spike = new_spike
                    lp, grad, s_cur = self._u_logp_grad(u, spike)
                hmc_resp_before = self.z_prob_given_s(
                    s_cur, spike) > 0.5

                restart = it == anneal_end
                if it in edges and len(win) > 1:
                    if dense_mass:
                        # Pool all chain/window states. A per-chain dense
                        # covariance is unidentifiable in these short windows
                        # and was exactly what made rare chains pathological in
                        # the 612-D run. Shrink off-diagonals, regularise, then
                        # clamp eigenvalues before Cholesky factorisation.
                        uw = torch.stack(win, dim=1)
                        # Estimate *within-chain* covariance.  Grand-mean
                        # centring would mistake chains occupying different
                        # spike/slab basins for posterior covariance and bake
                        # non-convergence into the metric itself.
                        uw = uw - uw.mean(1, keepdim=True)
                        uw = uw.reshape(-1, D)
                        nw = uw.shape[0]
                        covariance = uw.T @ uw / max(nw - 1, 1)
                        diagonal = torch.diag(torch.diagonal(covariance))
                        covariance = ((1 - dense_shrinkage) * covariance
                                      + dense_shrinkage * diagonal)
                        covariance = ((nw / (nw + 5.0)) * covariance
                                      + (5.0 / (nw + 5.0))
                                      * 1e-3 * torch.eye(D, device=dev))
                        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                        eigenvalues = eigenvalues.clamp(
                            dense_eigen_min, dense_eigen_max)
                        inv_mass = ((eigenvectors * eigenvalues[None, :])
                                    @ eigenvectors.T)
                        # Restore exact symmetry after float32 eigendecomposition.
                        inv_mass = 0.5 * (inv_mass + inv_mass.T)
                        inv_mass_chol = torch.linalg.cholesky(inv_mass)
                    elif shared_diagonal_mass:
                        uw = torch.stack(win, dim=1)
                        uw = uw - uw.mean(1, keepdim=True)
                        uw = uw.reshape(-1, D)
                        nw = uw.shape[0]
                        v = uw.var(0, unbiased=True)
                        inv_mass = ((nw / (nw + 5.0)) * v
                                    + 1e-3 * (5.0 / (nw + 5.0)))
                    else:
                        # Historical Stan-style regularisation of each chain's
                        # diagonal variance estimate.
                        v = torch.stack(win, dim=1).var(dim=1, unbiased=True)
                        nw = len(win)
                        inv_mass = (nw / (nw + 5.0)) * v \
                            + 1e-3 * (5.0 / (nw + 5.0))
                    win = []
                    restart = True
                if restart:                       # retune eps for the new scale
                    mu = torch.log(10 * eps)
                    h_bar = torch.zeros(chains, device=dev)
                    log_eps_bar = torch.zeros(chains, device=dev)
                    da_t = 0

                # p ~ N(0, M), M = inv(inv_mass); velocity = inv_mass @ p.
                noise = torch.randn(chains, D, generator=gen, device=dev)
                if dense_mass:
                    p = torch.linalg.solve_triangular(
                        inv_mass_chol.T, noise.T, upper=True).T
                    velocity = p @ inv_mass
                    kinetic = 0.5 * (p * velocity).sum(-1)
                else:
                    p = noise / inv_mass.sqrt()
                    velocity = p * inv_mass
                    kinetic = 0.5 * (p * velocity).sum(-1)
                h0 = -lp + kinetic
                # jittered trajectory length: a fixed L can resonate with the
                # target's periodicity and stop the chain moving
                n_l = int(torch.randint(max(1, n_leapfrog // 2), n_leapfrog + 1,
                                        (1,), generator=cpu_gen).item())
                u_new, p_new, grad_new = u, p + 0.5 * eps[:, None] * grad, grad
                lp_new, s_new = lp, s_cur
                for l in range(n_l):
                    velocity_new = (p_new @ inv_mass if dense_mass
                                    else p_new * inv_mass)
                    u_new = u_new + eps[:, None] * velocity_new
                    lp_new, grad_new, s_new = self._u_logp_grad(u_new, spike)
                    if l < n_l - 1:
                        p_new = p_new + eps[:, None] * grad_new
                p_new = p_new + 0.5 * eps[:, None] * grad_new
                velocity_new = (p_new @ inv_mass if dense_mass
                                else p_new * inv_mass)
                h1 = -lp_new + 0.5 * (p_new * velocity_new).sum(-1)

                dh = h0 - h1
                bad = ~torch.isfinite(dh) | (dh < -max_energy_err)
                a_prob = torch.where(bad, torch.zeros_like(dh),
                                     torch.exp(dh.clamp(max=0.0)))
                take = torch.rand(chains, generator=gen, device=dev) < a_prob
                u = torch.where(take[:, None], u_new, u)
                lp = torch.where(take, lp_new, lp)
                grad = torch.where(take[:, None], grad_new, grad)
                s_cur = torch.where(take[:, None], s_new, s_cur)
                if it >= warmup:
                    hmc_resp_after = self.z_prob_given_s(
                        s_cur, spike) > 0.5
                    hmc_switch += (hmc_resp_before != hmc_resp_after).sum(0)
                    hmc_coordinate_n += chains
                acc_sum += a_prob
                acc_n += 1

                if n_flip or event_flip_sweeps or pair_flip_sweeps:
                    lpri = self.flow.log_prob_s(s_cur)
                    llik = self.log_lik_marginal(s_cur, spike)
                    if n_flip:
                        (s_cur, lpri, llik, k_acc, k_select, k_switch,
                         k_coordinate_n) = self._mode_flip(
                            s_cur, lpri, llik, spike, gen, cpu_gen, dev,
                            n_flip, flip_block, flip_partner, flip_corr,
                            flip_candidates, flip_precision)
                        flip_acc = flip_acc + k_acc
                        flip_select += k_select
                        flip_n += n_flip * chains
                        flip_switch = flip_switch + k_switch
                        flip_coordinate_n += k_coordinate_n
                    if event_flip_sweeps:
                        (s_cur, lpri, llik, e_acc, e_select, e_switch,
                         e_coordinate_n) = self._event_mode_flip(
                            s_cur, lpri, llik, spike, gen, cpu_gen, dev,
                            event_flip_sweeps, event_block_metrics,
                            event_flip_candidates,
                            (it * event_flip_sweeps)
                            % len(event_block_metrics))
                        event_acc += e_acc
                        event_select += e_select
                        event_n += event_flip_sweeps * chains
                        event_switch += e_switch
                        event_coordinate_n += e_coordinate_n
                    if pair_flip_sweeps:
                        (s_cur, lpri, llik, p_acc, p_select, p_switch,
                         p_coordinate_n) = self._event_mode_flip(
                            s_cur, lpri, llik, spike, gen, cpu_gen, dev,
                            pair_flip_sweeps, pair_block_metrics,
                            pair_flip_candidates,
                            (it * pair_flip_sweeps) % len(pair_block_metrics))
                        pair_acc += p_acc
                        pair_select += p_select
                        pair_n += pair_flip_sweeps * chains
                        pair_switch += p_switch
                        pair_coordinate_n += p_coordinate_n
                    # unconditional: `if k_acc:` would read a device tensor and
                    # sync every iteration, and with n_flip sweeps some chain
                    # almost always moves, so the branch saved nothing anyway
                    u = self.flow.to_base_s(s_cur)
                    lp, grad, s_cur = self._u_logp_grad(u, spike)

                if it < warmup:
                    if anneal_end <= it < mass_end:
                        win.append(u.clone())
                    da_t += 1
                    eta = 1.0 / (da_t + t0)
                    h_bar = (1 - eta) * h_bar + eta * (target_accept - a_prob)
                    log_eps = mu - math.sqrt(da_t) / gamma * h_bar
                    w = da_t ** (-kappa)
                    log_eps_bar = w * log_eps + (1 - w) * log_eps_bar
                    eps = torch.exp(log_eps.clamp(-12.0, 2.0))
                    if it == warmup - 1:
                        eps = torch.exp(log_eps_bar.clamp(-12.0, 2.0))
                        acc_sum, acc_n = torch.zeros(chains, device=dev), 0
                        flip_acc, flip_n = torch.zeros((), device=dev), 0
                        flip_select = torch.zeros(D, device=dev)
                        flip_switch = torch.zeros(D, device=dev)
                        flip_coordinate_n = torch.zeros(D, device=dev)
                        hmc_switch = torch.zeros(D, device=dev)
                        hmc_coordinate_n = torch.zeros(D, device=dev)
                        event_acc, event_n = torch.zeros((), device=dev), 0
                        event_select = torch.zeros(D, device=dev)
                        event_switch = torch.zeros(D, device=dev)
                        event_coordinate_n = torch.zeros(D, device=dev)
                        pair_acc, pair_n = torch.zeros((), device=dev), 0
                        pair_select = torch.zeros(D, device=dev)
                        pair_switch = torch.zeros(D, device=dev)
                        pair_coordinate_n = torch.zeros(D, device=dev)
                else:
                    n_div += bad.float()
                    leapfrog_sum += n_l
                    leapfrog_n += 1
                    draws.append(s_cur.clone())
                    ll_trace.append(lp.clone())

                if verbose and it % 200 == 0:
                    tag = "warmup" if it < warmup else "sample"
                    event_text = (f", event {float(event_acc) / event_n:.3f}"
                                  if event_n else "")
                    pair_text = (f", pair {float(pair_acc) / pair_n:.3f}"
                                 if pair_n else "")
                    print(f"hmc {tag} {it}: logp {lp.mean():.1f}, "
                          f"step {eps.mean():.4f}, L {n_l}, "
                          f"accept {a_prob.mean():.2f}, "
                          f"flip {float(flip_acc) / max(flip_n, 1):.3f}"
                          f"{event_text}{pair_text}, div {int(n_div.sum())}",
                          flush=True)

            s_chains = torch.stack(draws, dim=1).cpu()        # (chains, n, D)
            log_prob = torch.stack(ll_trace, dim=1).cpu()     # (chains, n)
            # Keep the Rao-Blackwellised responsibility trace, not only its
            # mean. P(z=1|y) is the scientific output of RNPE, so convergence
            # must be inspectable on that functional as well as on latent s.
            z_resp = torch.stack([
                self.z_prob_given_s(s_chains[c].to(dev), self.spike_sd)
                for c in range(chains)]).cpu()
            zp = z_resp.mean(1)
            return {"s_chains": s_chains,
                    "s": s_chains.reshape(-1, D),
                    "z_resp_chains": z_resp,
                    "z_prob_chains": zp,
                    "z_prob": zp.mean(0),
                    # This trace is the complete base-space log posterior
                    # (standard-normal prior plus marginal error likelihood),
                    # not merely the likelihood.  Keep ``loglik`` as a
                    # compatibility alias for historical scripts, but expose
                    # the correctly named key to new diagnostics.
                    "log_prob": log_prob,
                    "loglik": log_prob,
                    "step": eps.cpu(),
                    "leapfrog_mean": (leapfrog_sum
                                      / max(leapfrog_n, 1)),
                    "inv_mass": inv_mass.cpu(),
                    "mass_matrix": mass_matrix,
                    "accept": (acc_sum / max(acc_n, 1)).cpu(),
                    "flip_accept": float(flip_acc) / max(flip_n, 1),
                    "flip_select_per_coordinate": flip_select.cpu(),
                    "flip_switch_rate": (float(flip_switch.sum())
                                         / max(float(flip_coordinate_n.sum()),
                                               1.0)),
                    "flip_switch_per_coordinate": flip_switch.cpu(),
                    "flip_attempt_per_coordinate": flip_coordinate_n.cpu(),
                    "hmc_switch_rate": (float(hmc_switch.sum())
                                        / max(float(hmc_coordinate_n.sum()),
                                              1.0)),
                    "hmc_switch_per_coordinate": hmc_switch.cpu(),
                    "hmc_attempt_per_coordinate": hmc_coordinate_n.cpu(),
                    "event_flip_accept": (float(event_acc) / event_n
                                          if event_n else float("nan")),
                    "event_flip_select_per_coordinate": event_select.cpu(),
                    "event_flip_switch_rate": (
                        float(event_switch.sum())
                        / float(event_coordinate_n.sum())
                        if float(event_coordinate_n.sum()) > 0
                        else float("nan")),
                    "event_flip_switch_per_coordinate": event_switch.cpu(),
                    "event_flip_attempt_per_coordinate": event_coordinate_n.cpu(),
                    "pair_flip_accept": (float(pair_acc) / pair_n
                                         if pair_n else float("nan")),
                    "pair_flip_select_per_coordinate": pair_select.cpu(),
                    "pair_flip_switch_rate": (
                        float(pair_switch.sum()) / float(pair_coordinate_n.sum())
                        if float(pair_coordinate_n.sum()) > 0
                        else float("nan")),
                    "pair_flip_switch_per_coordinate": pair_switch.cpu(),
                    "pair_flip_attempt_per_coordinate": pair_coordinate_n.cpu(),
                    "flip_block": flip_block,
                    "flip_candidates": flip_candidates,
                    "divergences": n_div.cpu()}
        finally:
            self.y = y_saved
            self.flow.to(flow_dev)


# ---------------------------------------------------------------------------
# Convergence diagnostics
# ---------------------------------------------------------------------------
#
# The pCN runs were assessed by how much three chains' flagged SETS overlapped
# (Jaccard). That is a non-standard diagnostic and a weak one: overlap of a
# thresholded top-k is unstable whenever probabilities are near-tied, so a low
# value cannot distinguish "chains disagree" from "the posterior is genuinely
# ambiguous". These are the conventional statistics on continuous functionals,
# which can be reported and argued with.

def split_rhat(x):
    """Split-R-hat (Gelman et al., BDA3 / Vehtari et al. 2021).

    x: (chains, draws) or (chains, draws, ...) -> statistic over the trailing
    shape. Each chain is halved first, so a chain that is internally trending
    fails even if all chains happen to sit at the same level.
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    m, n = x.shape[0], x.shape[1]
    if n < 4:
        return torch.full(x.shape[2:], float("nan"), dtype=torch.float64)
    h = n // 2
    y = torch.cat([x[:, :h], x[:, h:2 * h]], dim=0)          # (2m, h, ...)
    w = y.var(1, unbiased=True).mean(0)
    b = y.mean(1).var(0, unbiased=True) * h
    var_hat = (h - 1) / h * w + b / h
    return torch.sqrt((var_hat / w.clamp_min(1e-300)).clamp_min(0.0))


def _autocov(y):
    """y (rows, n) -> autocovariance at lags 0..n-1, FFT, denominator n."""
    n = y.shape[1]
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    c = y - y.mean(1, keepdim=True)
    f = torch.fft.rfft(c, n=nfft, dim=1)
    ac = torch.fft.irfft(f * torch.conj(f), n=nfft, dim=1)[:, :n]
    return ac / n


def ess(x):
    """Effective sample size, Geyer initial-positive-sequence (Stan's ESS).

    x: (chains, draws) or (chains, draws, D). Multi-chain: the autocorrelation
    is normalised by the between-chain variance too, so chains stuck in
    different places report a LOW ESS rather than a falsely high one -- which
    is the property that matters here.
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    tail = x.shape[2:]
    xf = x.reshape(x.shape[0], x.shape[1], -1)
    m, n, nd = xf.shape
    out = torch.empty(nd, dtype=torch.float64)
    for d in range(nd):
        y = xf[:, :, d]
        acov = _autocov(y)
        w = (acov[:, 0] * n / (n - 1)).mean()
        if not torch.isfinite(w) or w <= 0:
            out[d] = float("nan")
            continue
        b = y.mean(1).var(unbiased=True) * n if m > 1 else torch.zeros(())
        var_hat = (n - 1) / n * w + b / n
        rho = 1.0 - (w - acov.mean(0)) / var_hat
        pairs, t = [], 0
        while 2 * t + 1 < n:
            p = float(rho[2 * t] + rho[2 * t + 1])
            if p < 0:
                break
            pairs.append(p)
            t += 1
        for i in range(1, len(pairs)):                # enforce monotonicity
            pairs[i] = min(pairs[i], pairs[i - 1])
        tau = max(-1.0 + 2.0 * sum(pairs), 1.0 / math.log10(max(m * n, 11)))
        out[d] = m * n / tau
    return out.reshape(tail) if tail else out[0]


# ---------------------------------------------------------------------------
# Phase 6: richer, non-degenerate per-event summaries
# ---------------------------------------------------------------------------
#
# `build_summaries` above emits [log total, log largest polygon] per event. For
# the 67 (of 113) train events whose single polygon covers the whole event those
# two are IDENTICAL by construction, so ~30% of the 226 dims were exact
# duplicates and p(s) was supported on a lower-dimensional subspace (see
# PHASE_LOG "BUG (2026-08-10)"). The replacement below does two things:
#
#   1. more channels, chosen so that a *contaminated* observation has somewhere
#      to show up: contamination is small counts in low-intensity, low-exposure
#      polygons, which barely moves a total but moves the count-weighted mean
#      intensity and the spread across polygons a lot;
#   2. an empirical degeneracy filter (`degeneracy_mask`) that drops any channel
#      which is a deterministic FUNCTION of a channel already kept -- a strict
#      generalisation of the "top-polygon == total" rule, and one that also
#      catches nested polygons and coarsenings such as "number of nonzero
#      polygons == 1[total > 0]".

RICH_CHANNEL_NAMES = ("log_total", "log_top", "log_second", "n_nonzero",
                      "log_n_eff", "mmi_w", "logpop_w")
N_RICH = len(RICH_CHANNEL_NAMES)


def rich_summaries(poly_log, total_log, poly_event, n_events, poly_feat,
                   *, deq_seed=None, chunk=16384):
    """Per-event summary channels from polygon counts + event totals.

    poly_log   (N, P)  log(count + 10) for the NON-EMPTY polygons of the events
                       in question, in the order `poly_event` indexes
    total_log  (N, E)  log(total count + 10)
    poly_event (P,)    event index (0..E-1) per polygon column
    poly_feat  (P, 2)  [max_mmi, log_pop_total] for those same polygons
    deq_seed   int     dequantise (count + U(0,1)) with this seed; None = raw
                       integer counts, which is what the degeneracy filter needs

    Returns (N, E, 7) with channels RICH_CHANNEL_NAMES:
        log_total   log(T + 10)
        log_top     log(largest polygon + 10)
        log_second  log(second-largest polygon + 10)   [0 -> log 10]
        n_nonzero   number of polygons with count >= 1
        log_n_eff   log participation ratio (sum w)^2 / sum w^2 -- the
                    effective number of polygons carrying the deaths, i.e.
                    concentration; 0 for a one-polygon event
        mmi_w       count-weighted mean polygon max-MMI
        logpop_w    count-weighted mean polygon log-population

    The last two are the contamination-sensitive pair: a spurious death in a
    low-shaking, low-exposure polygon pulls both down while leaving the total
    essentially unchanged.

    Dequantisation (Theis et al. 2016) is applied to the COUNTS, so every
    channel is a continuous function of a continuous quantity and p(s) is
    absolutely continuous. Note the honest caveat: the "expected log-density
    lower-bounds the discrete log-likelihood" argument holds exactly for the
    identity map (log_total, log_top, ...), not for the nonlinear weighted
    means -- there dequantisation is a smoothing device, used because the
    alternative is a density with atoms and hence an unbounded objective.
    """
    from ..core.config import LOG_OFFSET
    N = total_log.shape[0]
    E = n_events
    P = poly_log.shape[1]
    mmi = poly_feat[:, 0]
    lpop = poly_feat[:, 1]
    gen = None
    if deq_seed is not None:
        gen = torch.Generator().manual_seed(int(deq_seed))
    out = torch.empty(N, E, N_RICH)

    def _counts(log_x):
        return (torch.exp(log_x) - LOG_OFFSET).clamp_min(0.0).round()

    for k0 in range(0, N, chunk):
        sl = slice(k0, min(k0 + chunk, N))
        c = _counts(poly_log[sl])                       # (n, P) integer counts
        T = _counts(total_log[sl])                      # (n, E)
        n = c.shape[0]
        if gen is not None:
            w = c + torch.rand(c.shape, generator=gen)
            Tq = T + torch.rand(T.shape, generator=gen)
            nz_noise = torch.rand(n, E, generator=gen)
        else:
            w, Tq, nz_noise = c, T, torch.zeros(n, E)

        idx = poly_event[None, :].expand(n, -1)
        # largest: init at 0 (not -1e9) so an event with no polygons reads 0
        m1 = torch.zeros(n, E)
        if P:
            m1.scatter_reduce_(1, idx, w, reduce="amax", include_self=True)
            # second largest = max over the strictly sub-maximal polygons. With
            # dequantised weights ties have probability zero, so this drops
            # exactly one polygon; on raw counts it gives the second DISTINCT
            # value, which is only ever used by the degeneracy filter.
            sub = torch.where(w < m1.gather(1, idx), w, torch.zeros_like(w))
            m2 = torch.zeros(n, E)
            m2.scatter_reduce_(1, idx, sub, reduce="amax", include_self=True)
            nnz = torch.zeros(n, E).scatter_add_(1, idx, (w >= 1.0).float())
            sw = torch.zeros(n, E).scatter_add_(1, idx, w)
            sw2 = torch.zeros(n, E).scatter_add_(1, idx, w * w)
            swm = torch.zeros(n, E).scatter_add_(1, idx, w * mmi[None, :])
            swp = torch.zeros(n, E).scatter_add_(1, idx, w * lpop[None, :])
        else:
            m2 = nnz = sw = sw2 = swm = swp = torch.zeros(n, E)

        pos = sw > 0
        n_eff = torch.where(pos, sw ** 2 / sw2.clamp_min(1e-12),
                            torch.ones_like(sw))
        out[sl, :, 0] = torch.log(Tq + LOG_OFFSET)
        out[sl, :, 1] = torch.log(m1 + LOG_OFFSET)
        out[sl, :, 2] = torch.log(m2 + LOG_OFFSET)
        out[sl, :, 3] = nnz + nz_noise
        out[sl, :, 4] = torch.log(n_eff)
        out[sl, :, 5] = torch.where(pos, swm / sw.clamp_min(1e-12),
                                    torch.zeros_like(sw))
        out[sl, :, 6] = torch.where(pos, swp / sw.clamp_min(1e-12),
                                    torch.zeros_like(sw))
    return out


def _determined_by(a, b, tol=1e-6, min_support=100):
    """True if b is a deterministic function of a on this sample.

    A finite sample cannot establish an arbitrary functional relationship when
    every value of ``a`` is unique: in that case *any* ``b`` appears to be a
    function of ``a``. The old implementation nevertheless returned True,
    which caused near-continuous channels such as ``mmi_w`` to spuriously
    "determine" independent summaries.

    Evidence therefore comes only from recurring, quantised values of ``a``.
    At least ``min_support`` observations must belong to such groups, and every
    recurring group must map to one value of ``b``. Exact duplicates are
    recognised directly even when their values are all unique. When evidence
    is too thin the function deliberately returns False, so the density keeps a
    possibly redundant coordinate rather than silently discarding information.
    """
    import numpy as np
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    if np.all(np.abs(a - b) <= tol):
        return True

    ka = np.round(a / tol).astype(np.int64)
    kb = np.round(b / tol).astype(np.int64)
    _, inverse, counts = np.unique(ka, return_inverse=True,
                                   return_counts=True)
    recurring = counts[inverse] >= 2
    if int(recurring.sum()) < int(min_support):
        return False
    ka, kb = ka[recurring], kb[recurring]
    n_a = len(np.unique(ka))
    n_pair = len(np.unique(np.stack([ka, kb], axis=1), axis=0))
    return n_pair == n_a


def degeneracy_mask(s_raw, s_deq, *, tol=1e-6, channel_names=RICH_CHANNEL_NAMES):
    """Which (event, channel) summary dims a density can safely be fitted to.

    s_raw / s_deq: (n_probe, E, C) summaries of the SAME bank simulations,
    built without and with dequantisation.

    Two tests, each addressing one of the two ways the Phase-4 flow diverged:

      * constant on the dequantised scale  -> a point mass; e.g. `log_second`
        and `log_n_eff` for a one-polygon event, which dequantisation cannot
        smooth because no count enters them;
      * functionally determined, on the RAW scale, by a channel already kept
        for the same event -> the pair is supported on a curve, so the joint
        density is unbounded. Checked in both directions: if the kept channel
        turns out to be the coarser of the two it is dropped instead, so the
        filter never discards the finer statistic.

    Deliberately NOT dropped: channels whose raw value is constant (an event
    the simulator essentially never kills anyone in) but which dequantisation
    makes continuous. Their marginal is ~U(log 10, log 11) -- a bounded density
    the flow handles -- and they are exactly where a contaminated observation
    shows up, so dropping them would blind the denoiser to the failure mode it
    exists to find.

    Returns (keep (E, C) bool, list of (event, channel, reason) strings).
    """
    E, C = s_raw.shape[1], s_raw.shape[2]
    keep = torch.ones(E, C, dtype=torch.bool)
    dropped = []
    sd_deq = s_deq.std(dim=0)                                # (E, C)
    for e in range(E):
        kept = []
        for c in range(C):
            if sd_deq[e, c] < tol:
                keep[e, c] = False
                dropped.append((e, c, "constant"))
                continue
            a = s_raw[:, e, c].numpy()
            drop_self = False
            for j in list(kept):
                b = s_raw[:, e, j].numpy()
                if _determined_by(b, a, tol):
                    drop_self = True
                    dropped.append((e, c, f"determined by {channel_names[j]}"))
                    break
                if _determined_by(a, b, tol):
                    keep[e, j] = False
                    kept.remove(j)
                    dropped.append((e, j, f"determined by {channel_names[c]}"))
            if drop_self:
                keep[e, c] = False
            else:
                kept.append(c)
    return keep, dropped


def atom_mass(s, keep_flat=None):
    """Largest share of a dimension's mass sitting on a single value.

    The second cause of the diverging marginal flow: log(count + 10) of an
    integer count puts ~42% of the median dimension's mass on one point, and a
    continuous density fitted to an atom is unbounded above. After
    dequantisation this should be ~1/N for every dimension, so it is a check
    that can fail rather than a plot to look at.
    """
    x = s.reshape(s.shape[0], -1)
    if keep_flat is not None:
        x = x[:, keep_flat]
    out = torch.empty(x.shape[1])
    for d in range(x.shape[1]):
        vals, counts = torch.unique(x[:, d], return_counts=True)
        out[d] = counts.max().float() / x.shape[0]
    return out


def deq_signal(s_a, s_b):
    """Per-dim correlation between two independent dequantisation draws of the
    same simulations.

    ~1 means the dimension is carried by the counts; ~0 means it is carried by
    the U(0,1) noise (an event whose simulated counts are almost always zero).
    Reported, not filtered on: a noise-dominated dimension is precisely one
    where the simulator says "no deaths here", so a nonzero observation there
    is the contamination signal the denoiser exists to flag.
    """
    a = s_a.reshape(s_a.shape[0], -1)
    b = s_b.reshape(s_b.shape[0], -1)
    a = a - a.mean(0)
    b = b - b.mean(0)
    num = (a * b).sum(0)
    den = (a.pow(2).sum(0).sqrt() * b.pow(2).sum(0).sqrt()).clamp_min(1e-12)
    return num / den


def dequantise(s, seed=None):
    """Make the count summaries continuous before fitting a density to them.

    The summaries are log(count + 10) of INTEGER counts, so each dimension is
    discrete with a large atom at count = 0 (measured on the univariate bank:
    the median dimension puts 42% of its mass on that one value, and 50 of 159
    dimensions put more than 50% there). A normalising flow fitted to that
    places an ever-taller spike on the atom and its log-likelihood diverges --
    which is why the marginal-flow ladder returned large NEGATIVE -log p that
    kept falling with training rather than converging.

    Standard remedy (Theis et al. 2016): model count + u with u ~ U(0,1)
    instead of count, which makes the density proper and bounded, and whose
    expected log-density lower-bounds the true discrete log-likelihood. Apply
    to the bank and the observation alike, or the two live on different scales.
    """
    from ..core.config import LOG_OFFSET
    c = (s.exp() - LOG_OFFSET).clamp_min(0.0)
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        u = torch.rand(c.shape, generator=g)
    else:
        u = torch.rand_like(c)
    return torch.log(c + u + LOG_OFFSET)
