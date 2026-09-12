"""Observation masks and metric-column names shared by report workflows."""
import torch
from .data import IMPACT_TYPES, multi_observed_vectors, multi_event_totals, observed_vectors

def flatten_scores(scores: dict, multivariate: bool) -> dict:
    row = {}
    if multivariate:
        impact_scores = scores["impacts"]
        for impact in IMPACT_TYPES:
            key = "building_damage" if impact == "buildDam" else impact
            for level in ("event", "polygon"):
                block = impact_scores[impact][level]
                for metric, value in block.items():
                    row[f"{key}_{level}_{metric}"] = value
            for metric in (
                "polygon_crps_equal_event",
                "polygon_twcrps100_equal_event",
                "polygon_zero_brier_equal_event",
                "C", "T", "Z", "S",
            ):
                if metric in impact_scores[impact]:
                    row[f"{key}_{metric}"] = impact_scores[impact][metric]
    else:
        for level, source in (
            ("event", scores["event"]),
            ("polygon", scores["polygon_nonempty"]),
        ):
            for metric, value in source.items():
                row[f"mortality_{level}_{metric}"] = value
        for metric in (
            "polygon_crps_equal_event",
            "polygon_twcrps100_equal_event",
            "polygon_zero_brier_equal_event",
            "C", "T", "Z", "S",
        ):
            if metric in scores:
                row[f"mortality_{metric}"] = scores[metric]
    return row

def conditioning_data(events, multi, bank: dict, model_id: str):
    multivariate = model_id.startswith("multivariate")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    if multivariate:
        observation = multi_observed_vectors(multi)
        log_total, available = multi_event_totals(events, multi)
        return {
            "poly_bank": bank["poly"][:, observation["train"]],
            "event_bank": bank["total"][:, train_event, :],
            "poly_observed": observation["log_obs"][observation["train"]][None, :],
            "event_observed": log_total[train_event][None, :, :],
            "available": available,
        }

    log_total, log_polygon, _, _, train_event_obs, train_polygon = observed_vectors(events)
    return {
        "poly_bank": bank["poly"][:, train_polygon],
        "event_bank": bank["total"][:, train_event_obs],
        "poly_observed": log_polygon[train_polygon][None, :],
        "event_observed": log_total[train_event_obs][None, :],
        "available": None,
    }



def renumber_events(ev_idx_all, keep_mask):
    """ev_idx_all (P,) event index per polygon over ALL events; keep_mask over
    events. Returns (kept-poly boolean, renumbered event idx 0..n_keep-1)."""
    poly_keep = keep_mask[ev_idx_all]
    kept_events = torch.where(keep_mask)[0]
    remap = torch.full((keep_mask.numel(),), -1, dtype=torch.long)
    remap[kept_events] = torch.arange(len(kept_events))
    return poly_keep, remap[ev_idx_all[poly_keep]]
