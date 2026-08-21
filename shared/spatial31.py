"""Phase 31 physical-distance spatial kernels and smooth MMI activation.

This module contains four isolated mortality candidates requested after the
Phase-30 full-training sweep.  The first three change only the local Student-t
field; the fourth keeps the established field and changes only the fixed MMI
activation rule.

Physical-distance kernels
-------------------------
The exported rasters are longitude/latitude grids.  The historical simulator
treated one degree in either direction as the same distance.  Here a local
equirectangular metric is frozen per event,

``dy = 111 km * dlat`` and ``dx = 111 km * cos(latitude) * dlon``.

Candidate ``km_exp`` uses ``C(d)=exp(-d/111 km)``.  Candidate
``km_matern32`` uses

``C(d)=(1+sqrt(3)d/ell) exp(-sqrt(3)d/ell)``

with ``ell=89.5807692397 km``.  This value makes the Matérn correlation at
111 km exactly equal to the current one-degree exponential correlation,
``exp(-1)``.  The comparison therefore changes smoothness, not the stated
one-degree effective correlation.

Candidate ``km_matern32_nugget`` adds
``sqrt(1-eta) Z_matern + sqrt(eta) epsilon`` with ``eta~Beta(1,4)``.  Marginal
variance is one for every eta and the eta=0 path is special-cased to be
bit-identical, including RNG consumption, to ``km_matern32``.

Smooth threshold
----------------
Candidate ``smooth_mmi`` retains thesis whole-predictor gating: the activation
multiplies the complete ``I + vulnerability + event + local`` predictor.  For
positive half-width ``w`` it is a compact cubic smoothstep from zero at
``I0-w`` to one at ``I0+w``.  ``I0=4.3`` is fixed and ``w~U(0,0.30)``.  The
exact boundary ``w=0`` calls the established hard-threshold Student-t path.

No observed outcome is loaded by this module.  Event latitude comes only from
the frozen raster geometry and the event-id projection.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from .config import (CELL_RES, DATA_DIR, LOG_OFFSET, MMI_THRESHOLD,
                     UNIFORM_BOUNDS)
from .nugget17 import NuggetPrior, nugget_bounds
from .robust_sim import NU_MAX, NU_MIN, StudentTPrior, StudentTSimulator


EARTH_KM_PER_DEGREE = 111.0
EXP_RANGE_KM = 111.0
MATCH_DISTANCE_KM = 111.0
MATERN32_MATCH_A = 2.1461932206205825
MATERN32_ELL_KM = math.sqrt(3.0) * MATCH_DISTANCE_KM / MATERN32_MATCH_A
SMOOTH_WIDTH_MAX = 0.30
NUGGET_SEED_OFFSET = 31_310_019
GRID_METADATA = DATA_DIR / "grid_metadata.feather"
IMPACT_ALL = DATA_DIR / "impact_all"


def _sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def student_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}


def smooth_threshold_bounds() -> dict[int, tuple[float, float]]:
    return {**student_bounds(), 13: (0.0, SMOOTH_WIDTH_MAX)}


def exponential_correlation(distance_km) -> torch.Tensor:
    distance = torch.as_tensor(distance_km, dtype=torch.float64)
    if bool((distance < 0).any()):
        raise ValueError("distance must be nonnegative")
    return torch.exp(-distance / EXP_RANGE_KM)


def matern32_correlation(distance_km) -> torch.Tensor:
    distance = torch.as_tensor(distance_km, dtype=torch.float64)
    if bool((distance < 0).any()):
        raise ValueError("distance must be nonnegative")
    scaled = math.sqrt(3.0) * distance / MATERN32_ELL_KM
    return (1.0 + scaled) * torch.exp(-scaled)


def physical_grid_spacing(latitude: float) -> tuple[float, float]:
    """Return fixed local ``(dy, dx)`` in km for one 2.5-arcmin cell."""

    cosine = math.cos(math.radians(float(latitude)))
    if not math.isfinite(cosine) or cosine <= 0.10:
        raise ValueError("event midpoint latitude is invalid for local metric")
    dy = EARTH_KM_PER_DEGREE * CELL_RES
    return dy, dy * cosine


def physical_coordinates(ncol: int, flat_idx: torch.Tensor,
                         latitude: float) -> torch.Tensor:
    """Physical ``(north_km, east_km)`` coordinates at selected grid cells."""

    index = torch.as_tensor(flat_idx, dtype=torch.long).detach().cpu()
    if index.ndim != 1 or len(index) == 0 or int(index.min()) < 0:
        raise ValueError("flat grid indices must be a nonempty nonnegative vector")
    dy, dx = physical_grid_spacing(latitude)
    row = (index // int(ncol)).to(torch.float64) * dy
    column = (index % int(ncol)).to(torch.float64) * dx
    return torch.stack((row, column), dim=1)


def exact_physical_covariance(ncol: int, flat_idx: torch.Tensor,
                              latitude: float, family: str) -> torch.Tensor:
    coordinate = physical_coordinates(ncol, flat_idx, latitude)
    delta = coordinate[:, None, :] - coordinate[None, :, :]
    distance = torch.sqrt(delta.square().sum(2))
    if family == "exponential":
        return exponential_correlation(distance)
    if family == "matern32":
        return matern32_correlation(distance)
    raise ValueError("family must be 'exponential' or 'matern32'")


_FAST_SIZES: list[int] | None = None


def _next_fast_size(value: int) -> int:
    global _FAST_SIZES
    if _FAST_SIZES is None:
        values = set()
        power2 = 1
        while power2 <= 1 << 20:
            power3 = power2
            while power3 <= 1 << 20:
                power5 = power3
                while power5 <= 1 << 20:
                    values.add(power5)
                    power5 *= 5
                power3 *= 3
            power2 *= 2
        _FAST_SIZES = sorted(values)
    import bisect
    position = bisect.bisect_left(_FAST_SIZES, int(value))
    if position == len(_FAST_SIZES):
        raise ValueError("requested FFT embedding exceeds supported size")
    return _FAST_SIZES[position]


class PhysicalKmGRFSampler:
    """Exact-at-cells/embedded-on-grid sampler for a fixed physical kernel."""

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 latitude: float, family: str, *, dtype=torch.float32,
                 device=None, cholesky_max_cells: int = 1_500):
        if family not in {"exponential", "matern32"}:
            raise ValueError("unsupported physical-km covariance family")
        self.nrow, self.ncol = int(nrow), int(ncol)
        self.flat_idx = torch.as_tensor(flat_idx, dtype=torch.long).detach().cpu()
        if len(self.flat_idx) == 0 or int(self.flat_idx.max()) >= self.nrow * self.ncol:
            raise ValueError("physical-km sampler indices exceed the grid")
        self.latitude, self.family = float(latitude), family
        self.dtype = dtype
        self.device = torch.device(device or "cpu")
        self.dy, self.dx = physical_grid_spacing(latitude)
        self._pending = None
        self._cholesky = len(self.flat_idx) <= int(cholesky_max_cells)
        if self._cholesky:
            covariance = exact_physical_covariance(
                self.ncol, self.flat_idx, self.latitude, self.family)
            covariance = covariance + 1e-10 * torch.eye(
                len(self.flat_idx), dtype=torch.float64)
            self.factor = torch.linalg.cholesky(covariance).to(
                dtype=self.dtype, device=self.device)
        else:
            # Use the common 111-km matched-correlation distance for both
            # families so padding cannot itself favour one smoothness family.
            pad_y = int(math.ceil(5.0 * MATCH_DISTANCE_KM / self.dy))
            pad_x = int(math.ceil(5.0 * MATCH_DISTANCE_KM / self.dx))
            min_y = int(math.ceil(10.0 * MATCH_DISTANCE_KM / self.dy))
            min_x = int(math.ceil(10.0 * MATCH_DISTANCE_KM / self.dx))
            rows = _next_fast_size(max(self.nrow + pad_y, min_y))
            columns = _next_fast_size(max(self.ncol + pad_x, min_x))
            for _attempt in range(5):
                eigenvalues = self._eigenvalues(rows, columns)
                tolerance = -1e-9 * float(eigenvalues.max())
                if float(eigenvalues.min()) >= tolerance:
                    break
                rows = _next_fast_size(int(math.ceil(rows * 1.5)))
                columns = _next_fast_size(int(math.ceil(columns * 1.5)))
            else:
                negative = (-eigenvalues).clamp_min(0).sum()
                positive = eigenvalues.clamp_min(0).sum().clamp_min(1e-15)
                if float(negative / positive) > 1e-3:
                    raise ValueError("Phase31 circulant embedding is not PSD")
            self.rows, self.columns = rows, columns
            self.sqrt_eigenvalues = torch.sqrt(
                eigenvalues.clamp_min(0) / (rows * columns)).to(
                    dtype=self.dtype, device=self.device)
            self.flat_idx_device = self.flat_idx.to(self.device)

    def _kernel(self, distance: torch.Tensor) -> torch.Tensor:
        if self.family == "exponential":
            return exponential_correlation(distance)
        return matern32_correlation(distance)

    def _eigenvalues(self, rows: int, columns: int) -> torch.Tensor:
        y = torch.arange(rows, dtype=torch.float64)
        x = torch.arange(columns, dtype=torch.float64)
        y = torch.minimum(y, rows - y) * self.dy
        x = torch.minimum(x, columns - x) * self.dx
        distance = torch.sqrt(y[:, None].square() + x[None, :].square())
        return torch.fft.fft2(self._kernel(distance)).real

    def reset(self) -> None:
        self._pending = None

    def draw(self, n: int) -> torch.Tensor:
        if int(n) <= 0:
            raise ValueError("draw count must be positive")
        if self._cholesky:
            normal = torch.randn(int(n), len(self.flat_idx), dtype=self.dtype,
                                 device=self.device)
            return normal @ self.factor.T
        pieces = []
        remaining = int(n)
        if self._pending is not None:
            take = min(remaining, len(self._pending))
            pieces.append(self._pending[:take])
            self._pending = (self._pending[take:]
                             if take < len(self._pending) else None)
            remaining -= take
        if remaining:
            pairs = (remaining + 1) // 2
            noise = torch.randn(pairs, self.rows, self.columns, 2,
                                dtype=self.dtype, device=self.device)
            fields = torch.fft.fft2(
                self.sqrt_eigenvalues * torch.view_as_complex(noise))
            fields = torch.cat((fields.real, fields.imag), dim=0)
            fields = fields[:, :self.nrow, :self.ncol].reshape(
                2 * pairs, -1)[:, self.flat_idx_device]
            if len(fields) > remaining:
                self._pending = fields[remaining:]
            pieces.append(fields[:remaining])
        return torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]


def load_event_midpoint_latitudes(events) -> tuple[list[float], dict]:
    """Load outcome-blind event midpoint latitudes from frozen grid geometry."""

    import pandas as pd

    grid = pd.read_feather(GRID_METADATA)
    projection = pd.read_feather(IMPACT_ALL, columns=["event_i"])
    if len(grid) != len(projection) or len(grid) != 170:
        raise RuntimeError("Phase31 grid/event projection length changed")
    by_id = {int(event_id): position
             for position, event_id in enumerate(projection["event_i"])}
    latitudes = []
    geometry = []
    for event in events:
        if event.event_id not in by_id:
            raise RuntimeError(f"{event.name}: absent from grid projection")
        row = grid.iloc[by_id[event.event_id]]
        if int(row.nrow) != event.nrow or int(row.ncol) != event.ncol \
                or abs(float(row.res_x) - CELL_RES) > 1e-9 \
                or abs(float(row.res_y) - CELL_RES) > 1e-9:
            raise RuntimeError(f"{event.name}: Phase31 grid geometry mismatch")
        latitude = 0.5 * (float(row.ymin) + float(row.ymax))
        physical_grid_spacing(latitude)
        latitudes.append(latitude)
        geometry.append({"event_id": int(event.event_id), "name": event.name,
                         "latitude": latitude, "nrow": int(row.nrow),
                         "ncol": int(row.ncol), "res_x": float(row.res_x),
                         "res_y": float(row.res_y)})
    digest = hashlib.sha256(json.dumps(
        geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return latitudes, {
        "grid_metadata": {"path": str(GRID_METADATA.resolve()),
                          "sha256": _sha(GRID_METADATA)},
        "impact_event_id_projection": {
            "path": str(IMPACT_ALL.resolve()), "sha256": _sha(IMPACT_ALL),
            "columns_loaded": ["event_i"], "numeric_outcome_column_loaded": False},
        "event_geometry_sha256": digest,
        "event_midpoint_latitude_sha256": _tensor_sha(torch.tensor(
            latitudes, dtype=torch.float64)),
        "distance_rule": (
            "local equirectangular: 111 km/degree latitude and "
            "111*cos(event-midpoint latitude) km/degree longitude"),
        "uses_observed_outcomes": False,
    }


class _PhysicalKmStudentTSimulator(StudentTSimulator):
    covariance_family: str

    def __init__(self, events, latitudes: list[float], *,
                 covariance_family: str, **kwargs):
        if len(latitudes) != len(events):
            raise ValueError("one midpoint latitude is required per event")
        if covariance_family not in {"exponential", "matern32"}:
            raise ValueError("invalid Phase31 covariance family")
        self.latitudes = [float(value) for value in latitudes]
        self.covariance_family = covariance_family
        super().__init__(events, **kwargs)

    def _grf_for(self, i: int):
        if i not in self._grf:
            event = self.events[i]
            self._grf[i] = PhysicalKmGRFSampler(
                event.nrow, event.ncol, event.exposed_idx, self.latitudes[i],
                self.covariance_family, dtype=self.dtype, device=self.device)
        return self._grf[i]


class KmExponentialStudentTSimulator(_PhysicalKmStudentTSimulator):
    def __init__(self, events, latitudes: list[float], **kwargs):
        super().__init__(events, latitudes,
                         covariance_family="exponential", **kwargs)


class KmMatern32StudentTSimulator(_PhysicalKmStudentTSimulator):
    def __init__(self, events, latitudes: list[float], **kwargs):
        super().__init__(events, latitudes, covariance_family="matern32",
                         **kwargs)


def variance_preserving_nugget(structured: torch.Tensor,
                               independent: torch.Tensor,
                               eta: torch.Tensor) -> torch.Tensor:
    if structured.shape != independent.shape or eta.ndim != 1 \
            or len(eta) != len(structured):
        raise ValueError("nugget mixture axes do not align")
    eta = eta.to(device=structured.device, dtype=structured.dtype).clamp(0, 1)
    return (torch.sqrt(1.0 - eta)[:, None] * structured
            + torch.sqrt(eta)[:, None] * independent)


class KmMatern32NuggetStudentTSimulator(KmMatern32StudentTSimulator):
    """Matched Matérn field plus an inferable variance-preserving iid nugget."""

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        outer_seed = int(torch.initial_seed()) if seed is None else int(seed)
        if seed is not None or getattr(self, "_nugget_outer_seed", None) != outer_seed:
            self._nugget_outer_seed = outer_seed
            self._nugget_generators = {}
        return super().simulate(theta, subset=subset, seed=seed,
                                log_scale=log_scale)

    def _iid_nugget(self, i: int, shape: torch.Size) -> torch.Tensor:
        if not hasattr(self, "_nugget_generators"):
            self._nugget_outer_seed = int(torch.initial_seed())
            self._nugget_generators = {}
        if i not in self._nugget_generators:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self._nugget_outer_seed + NUGGET_SEED_OFFSET
                                  + 1_000_003 * int(i))
            self._nugget_generators[i] = generator
        return torch.randn(shape, dtype=self.dtype, device=self.device,
                           generator=self._nugget_generators[i])

    def _draw_errors(self, i, theta, sigma, tau):
        eta = theta[:, 13].clamp(0.0, 1.0)
        if bool(torch.all(eta == 0).item()):
            return super()._draw_errors(i, theta[:, :13], sigma, tau)
        batch = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        event_t = torch.distributions.StudentT(df=nu).sample()[:, None]
        eps_event = sigma[:, None] * event_t.to(self.dtype)
        structured = self._grf_for(i).draw(batch)
        chi = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        scale = torch.sqrt(nu / chi).to(self.dtype)[:, None]
        independent = self._iid_nugget(i, structured.shape)
        mixed = variance_preserving_nugget(structured, independent, eta)
        xi = (tau * sigma)[:, None] * mixed * scale
        return eps_event, xi


def smooth_mmi_activation(mmi: torch.Tensor, width: torch.Tensor | float,
                          threshold: float = MMI_THRESHOLD) -> torch.Tensor:
    """Compact C1 activation; output shape is ``(B,J)``."""

    mmi = torch.as_tensor(mmi)
    width = torch.as_tensor(width, dtype=mmi.dtype, device=mmi.device).reshape(-1)
    if bool((width < 0).any()) or bool((width > SMOOTH_WIDTH_MAX + 1e-7).any()):
        raise ValueError("smooth MMI width is outside its frozen support")
    hard = (mmi[None, :] >= float(threshold)).to(mmi.dtype).expand(len(width), -1)
    safe = width.clamp_min(torch.finfo(mmi.dtype).eps)[:, None]
    position = ((mmi[None, :] - (float(threshold) - safe)) / (2.0 * safe))
    position = position.clamp(0.0, 1.0)
    soft = position.square() * (3.0 - 2.0 * position)
    return torch.where((width == 0)[:, None], hard, soft)


class SmoothThresholdPrior:
    n_params = 14
    bounds = smooth_threshold_bounds()

    def __init__(self):
        self.base = StudentTPrior()

    def sample(self, n: int) -> torch.Tensor:
        width = SMOOTH_WIDTH_MAX * torch.rand(int(n), 1)
        return torch.cat((self.base.sample(int(n)), width), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None]
        if theta.ndim != 2 or theta.shape[1] != 14:
            raise ValueError("smooth-threshold theta must have 14 columns")
        base = self.base.log_prob(theta[:, :13]).to(theta.device)
        width = theta[:, 13]
        ok = (width >= 0) & (width <= SMOOTH_WIDTH_MAX)
        density = torch.full_like(base, -math.log(SMOOTH_WIDTH_MAX))
        return base + torch.where(ok, density, torch.full_like(base, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(self.log_prob(theta))


class SmoothMMIThresholdStudentTSimulator(StudentTSimulator):
    """Student-t simulator with smooth whole-predictor MMI activation."""

    def _simulate_event(self, i: int, theta: torch.Tensor):
        width = theta[:, 13]
        if bool(torch.all(width == 0).item()):
            return super()._simulate_event(i, theta[:, :13])

        event = self.events[i]
        prep = self._prep[i]
        batch = theta.shape[0]
        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        eps_event, xi = self._draw_errors(i, theta[:, :13], sigma, tau)
        vulnerability_cell = beta_cov @ prep["covs"].T
        base = vulnerability_cell + eps_event + xi

        night, first_hazard = prep["night"], prep["first_haz"]
        interaction = (night * first_hazard if self.use_legacy_interaction
                       else prep["first_haz_night"])
        vulnerability_hazard = (
            b_night[:, None] * night[None, :]
            + b_first[:, None] * first_hazard[None, :]
            + b_nf[:, None] * interaction[None, :])
        vulnerability_hazard = vulnerability_hazard + self._extra_vuln_haz(
            i, theta[:, :13])

        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        for hazard in range(event.n_haz):
            mmi, _below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            complete = (mmi[None, :] + base
                        + vulnerability_hazard[:, hazard:hazard + 1]
                        + self._extra_vuln_cell(
                            i, theta[:, :13], hazard, mmi))
            activation = smooth_mmi_activation(mmi, width)
            latent = activation * complete
            probability = self._link_cdf(
                (latent - mu[:, None]) / kappa[:, None], theta[:, :13])
            probability = torch.where(valid[None, :], probability,
                                      torch.zeros_like(probability)).clamp(0, 1)
            draw = torch.distributions.Binomial(
                total_count=remaining, probs=probability,
                validate_args=False).sample()
            deaths += draw
            remaining = (remaining - draw).clamp_min(0)
        total = deaths.sum(1)
        if prep["poly_mat"] is None:
            polygon = torch.zeros(batch, 0, dtype=self.dtype,
                                  device=self.device)
        else:
            polygon = deaths @ prep["poly_mat"].T
        return total, polygon


# Named aliases keep the runner registry literal and make checkpoint metadata
# unambiguous without wrapping the unchanged 13-dimensional prior.
KmExponentialPrior = StudentTPrior
KmMatern32Prior = StudentTPrior
KmMatern32NuggetPrior = NuggetPrior
km_matern32_nugget_bounds = nugget_bounds


def mechanism_metadata() -> dict[str, dict]:
    match_exp = float(exponential_correlation(MATCH_DISTANCE_KM))
    match_matern = float(matern32_correlation(MATCH_DISTANCE_KM))
    return {
        "km_exp": {
            "parameter_dimension": 13,
            "kernel": "exp(-distance_km/111)",
            "physical_range_km": EXP_RANGE_KM,
            "longitude_metric": "111*cos(event-midpoint-latitude) km/degree",
            "latitude_metric": "111 km/degree",
            "fixed_family_no_extra_parameter": True,
        },
        "km_matern32": {
            "parameter_dimension": 13,
            "kernel": "(1+sqrt(3)d/ell)*exp(-sqrt(3)d/ell)",
            "ell_km": MATERN32_ELL_KM,
            "match_distance_km": MATCH_DISTANCE_KM,
            "correlation_at_match": match_matern,
            "matched_exponential_correlation": match_exp,
            "fixed_family_no_extra_parameter": True,
        },
        "km_matern32_nugget": {
            "parameter_dimension": 14,
            "kernel": "sqrt(1-eta)*Matern32 + sqrt(eta)*iid_normal",
            "eta_prior": "Beta(1,4)", "eta_support": [0.0, 1.0],
            "exact_null": "eta=0 is bit-identical to km_matern32",
            "marginal_variance_preserved": True,
        },
        "smooth_mmi": {
            "parameter_dimension": 14, "threshold_i0": MMI_THRESHOLD,
            "transition": "compact cubic smoothstep over [I0-w,I0+w]",
            "width_prior": f"Uniform(0,{SMOOTH_WIDTH_MAX})",
            "exact_null": "w=0 is bit-identical hard whole-predictor gating",
            "whole_predictor_gated": True,
        },
    }

