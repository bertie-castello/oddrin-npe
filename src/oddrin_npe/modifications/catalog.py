"""Stable semantic names for model-level modifications.

Implementations are loaded lazily so importing the catalog does not initialise
data, Torch devices or optional experiment dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Modification:
    id: str
    label: str
    module: str
    mechanism: str

    def load(self):
        return import_module(self.module)


MODIFICATIONS = {
    item.id: item
    for item in (
        Modification("grf_range", "Alternative GRF range", "oddrin_npe._legacy.rhoprofile", "spatial"),
        Modification("two_scale_grf", "Two-scale GRF", "oddrin_npe.modifications.two_scale_grf", "spatial"),
        Modification("physical_grf", "Physical-distance GRF", "oddrin_npe.modifications.spatial_covariance", "spatial"),
        Modification("nugget", "Mortality nugget", "oddrin_npe.modifications.nugget", "spatial"),
        Modification("joint_nugget", "Joint-impact nugget", "oddrin_npe.modifications.joint_nugget", "spatial"),
        Modification("hazard_sharing", "Hazard sharing", "oddrin_npe.modifications.hazard_sharing", "dependence"),
        Modification("joint_hazard_sharing", "Joint-impact hazard sharing", "oddrin_npe.modifications.joint_hazard_sharing", "dependence"),
        Modification("joint_range_mixture", "Joint-impact GRF range mixture", "oddrin_npe._legacy.jointrange28", "spatial"),
        Modification("nonlinear_mmi", "Nonlinear MMI response", "oddrin_npe.modifications.nonlinear_mmi", "fragility"),
        Modification("smooth_mmi", "Smooth MMI activation", "oddrin_npe.modifications.smooth_mmi", "fragility"),
        Modification("nonstationary_variance", "Nonstationary variance", "oddrin_npe.modifications.nonstationary_variance", "latent_error"),
        Modification("reporting_error", "Reporting-error observation model", "oddrin_npe.modifications.reporting_error", "observation"),
        Modification("polygon_reporting", "Polygon reporting model", "oddrin_npe.modifications.polygon_reporting", "observation"),
        Modification("shakemap_uncertainty", "ShakeMap uncertainty", "oddrin_npe.modifications.shakemap_uncertainty", "hazard"),
        Modification("separate_tail_indices", "Separate event/local tail indices", "oddrin_npe.modifications.separate_tail_indices", "latent_error"),
        Modification("magnitude_error", "Magnitude-dependent event error", "oddrin_npe.simulation.robust", "latent_error"),
        Modification("magnitude_interaction", "Magnitude-intensity interaction", "oddrin_npe.simulation.robust", "fragility"),
        Modification("pooled_scale", "Magnitude-dependent pooled scale", "oddrin_npe.simulation.robust", "latent_error"),
        Modification("robit_link", "Student-t fragility link", "oddrin_npe.simulation.robust", "fragility"),
        Modification("skew_t_errors", "Skew-Student-t latent errors", "oddrin_npe.simulation.robust", "latent_error"),
        Modification("latent_polygon_effect", "Latent polygon random effect", "oddrin_npe._legacy.latentpoly", "latent_error"),
        Modification("zero_hurdle", "Occurrence/severity hurdle", "oddrin_npe._legacy.zerohurdle", "observation"),
        Modification("active_r_threshold", "Active-R threshold ordering", "oddrin_npe._legacy.active_r_threshold22", "fragility"),
        Modification("separate_impact_correlations", "Separate event/local impact correlations", "oddrin_npe._legacy.phase31_multivariate", "dependence"),
        Modification("impact_specific_tau", "Impact-specific local scales", "oddrin_npe._legacy.phase31_multivariate", "spatial"),
        Modification("impact_vulnerability_scale", "Impact-specific vulnerability scales", "oddrin_npe._legacy.phase31_multivariate", "fragility"),
        Modification("two_factor_lmc", "Two-factor coregionalisation", "oddrin_npe._legacy.phase31_multivariate", "dependence"),
    )
}


def get_modification(modification_id: str) -> Modification:
    try:
        return MODIFICATIONS[modification_id]
    except KeyError as exc:
        choices = ", ".join(sorted(MODIFICATIONS))
        raise KeyError(
            f"unknown modification {modification_id!r}; choose one of: {choices}"
        ) from exc
