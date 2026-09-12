"""Student-t latent errors and priors used by the report models."""
import torch
from ..core.priors import Prior
from .mortality import MortalitySimulator

NU_MIN, NU_MAX = 2.0, 30.0

class StudentTSimulator(MortalitySimulator):
    """Heavy-tailed latent errors (the other half of model-level fix iii).

    theta has 13 columns: the 12 base parameters + nu (degrees of freedom).
      eps_event = sigma * t_nu                       (event-wide)
      xi        = tau * sigma * Z * sqrt(nu / W),  W ~ chi^2_nu per event
    i.e. the GRF is given a per-event scale mixture: spatial correlation is
    preserved but marginal amplitudes are Student-t with the same nu.
    nu ~ U(2, 30): nu -> 30 recovers ~Gaussian, so the data chooses the
    tail weight. sigma/tau remain scale (not sd) parameters.
    """

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        t = torch.distributions.StudentT(df=nu).sample()[:, None]        # (B,1)
        eps_event = sigma[:, None] * t.to(self.dtype)
        Z = self._grf_for(i).draw(B)                                      # (B,J)
        w = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)      # (B,)
        scale = torch.sqrt(nu / w).to(self.dtype)[:, None]
        xi = (tau * sigma)[:, None] * Z * scale
        return eps_event, xi

class StudentTPrior:
    """12 base params + nu ~ U(2, 30)."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        return torch.cat([self.base.sample(n), nu], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
        return lp + torch.where(
            ok, torch.tensor(-math.log(NU_MAX - NU_MIN)),
            torch.tensor(-torch.inf))

class ExtraParamPrior:
    """StudentT base (13 params) + one extra parameter, either
    Laplace(0, scale) or U(lo, hi)."""

    def __init__(self, kind="laplace", a=0.0, b=0.2):
        self.base = Prior()
        self.kind = kind
        self.a, self.b = a, b

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        if self.kind == "laplace":
            x = torch.distributions.Laplace(self.a, self.b).sample((n, 1))
        else:
            x = self.a + torch.rand(n, 1) * (self.b - self.a)
        return torch.cat([self.base.sample(n), nu, x], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
        lp = lp + torch.where(ok, torch.tensor(-math.log(NU_MAX - NU_MIN)),
                              torch.tensor(-torch.inf))
        if self.kind == "laplace":
            return lp + torch.distributions.Laplace(self.a, self.b).log_prob(
                theta[:, 13])
        ok2 = (theta[:, 13] >= self.a) & (theta[:, 13] <= self.b)
        return lp + torch.where(ok2, torch.tensor(-math.log(self.b - self.a)),
                                torch.tensor(-torch.inf))
