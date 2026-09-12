"""Theta-independent context features for polygons and events.

These replace the missing `event_summaries` file (Pop4-Pop9 exposure-by-MMI
bins) -- computed directly from the event feathers -- and extend it to
polygon level. Used for OOD diagnostics (Phase 1) and as conditioning
context in the embedding network (Phase 2).

Conventions: MMI per cell = max over hazards (NaN-safe); populations enter
as log1p; all features are finite (empty polygons get zeros).
"""
import torch

from .data import Event

MMI_BIN_EDGES = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]  # Pop4..Pop8 = [k, k+1), Pop9 = [9, inf)

POLY_FEATURE_NAMES = (
    ["log_pop_total"]
    + [f"log_pop_mmi{k}" for k in range(4, 9)] + ["log_pop_mmi9plus"]
    + ["max_mmi", "mean_mmi_popw", "log_n_cells", "is_empty"]
)
EVENT_FEATURE_NAMES = (
    ["log_pop_total"]
    + [f"log_pop_mmi{k}" for k in range(4, 9)] + ["log_pop_mmi9plus"]
    + ["max_mmi", "mean_mmi_popw", "log_n_cells", "n_haz", "log_n_poly"]
)


def _cell_mmi(event: Event) -> torch.Tensor:
    """Per-cell max MMI over hazards (cells are exposed => at least one non-NaN)."""
    return torch.nan_to_num(event.haz_mmi, nan=-torch.inf).max(dim=1).values


def _bin_features(pop: torch.Tensor, mmi: torch.Tensor):
    """[log1p total pop, log1p pop per MMI bin (6), max MMI, pop-weighted mean MMI]."""
    feats = [torch.log1p(pop.sum())]
    for k, lo in enumerate(MMI_BIN_EDGES):
        hi = MMI_BIN_EDGES[k + 1] if k + 1 < len(MMI_BIN_EDGES) else torch.inf
        m = (mmi >= lo) & (mmi < hi)
        feats.append(torch.log1p(pop[m].sum()))
    if len(pop):
        wmean = (pop * mmi).sum() / pop.sum().clamp_min(1e-9)
        feats += [mmi.max(), wmean]
    else:
        feats += [torch.tensor(0.0), torch.tensor(0.0)]
    return feats


def polygon_features(event: Event) -> torch.Tensor:
    """(P, 11) features per polygon."""
    mmi = _cell_mmi(event)
    rows = []
    for p, idx in enumerate(event.poly_cell_idx):
        if len(idx) == 0:
            rows.append(torch.zeros(len(POLY_FEATURE_NAMES)))
            rows[-1][-1] = 1.0  # is_empty
            continue
        f = _bin_features(event.pop[idx], mmi[idx])
        f += [torch.log1p(torch.tensor(float(len(idx)))), torch.tensor(0.0)]
        rows.append(torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in f]))
    return torch.stack(rows) if rows else torch.zeros(0, len(POLY_FEATURE_NAMES))


def event_features(event: Event) -> torch.Tensor:
    """(13,) features per event."""
    mmi = _cell_mmi(event)
    f = _bin_features(event.pop, mmi)
    f += [torch.log1p(torch.tensor(float(event.n_cells))),
          torch.tensor(float(event.n_haz)),
          torch.log1p(torch.tensor(float(event.n_poly)))]
    return torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in f])


def all_polygon_features(events: list[Event], subset: str = "All") -> torch.Tensor:
    keep = [e for e in events if subset == "All" or e.flag == subset]
    return torch.cat([polygon_features(e) for e in keep], dim=0)


def all_event_features(events: list[Event], subset: str = "All") -> torch.Tensor:
    keep = [e for e in events if subset == "All" or e.flag == subset]
    return torch.stack([event_features(e) for e in keep], dim=0)


# --- Multivariate variants (Phase 4) ------------------------------------------
# Same features, but computed for EVERY impact type's polygons and returned in
# data.multi_observed_vectors() order (event -> impact type -> polygon), plus
# building exposure -- which is what sets the scale of a buildDam observation
# the way population sets the scale of a mortality one.

BUILDING_MMI_FEATURE_NAMES = (
    [f"log_buildings_mmi{k}" for k in range(4, 9)]
    + ["log_buildings_mmi9plus"]
)
MULTI_POLY_FEATURE_NAMES = list(POLY_FEATURE_NAMES) + ["log_buildings"]
MULTI_EVENT_FEATURE_NAMES = list(EVENT_FEATURE_NAMES) + [
    "has_buildings", "log_buildings_total",
    "avail_total_mort", "avail_total_disp", "avail_total_bd",
    "log_n_poly_disp", "log_n_poly_bd",
]


def _building_mmi_features(buildings, mmi) -> list[torch.Tensor]:
    """Log building exposure in the same six fixed MMI bins as population."""
    if buildings is None:
        return [torch.tensor(0.0) for _ in MMI_BIN_EDGES]
    features = []
    for k, lo in enumerate(MMI_BIN_EDGES):
        hi = MMI_BIN_EDGES[k + 1] if k + 1 < len(MMI_BIN_EDGES) else torch.inf
        mask = (mmi >= lo) & (mmi < hi)
        features.append(torch.log1p(buildings[mask].sum()))
    return features


def multi_polygon_features(events, multi, subset: str = "All",
                           buildings_by_mmi: bool = False) -> torch.Tensor:
    """Static features per polygon observation, for all impact types."""
    from .data import IMPACT_TYPES
    feature_names = (MULTI_POLY_FEATURE_NAMES + BUILDING_MMI_FEATURE_NAMES
                     if buildings_by_mmi else MULTI_POLY_FEATURE_NAMES)
    rows = []
    for e, m in zip(events, multi):
        if subset != "All" and e.flag != subset:
            continue
        mmi = _cell_mmi(e)
        for ty in IMPACT_TYPES:
            for o in m.of(ty):
                idx = o.cell_idx
                if len(idx) == 0:
                    rows.append(torch.zeros(len(feature_names)))
                    rows[-1][len(POLY_FEATURE_NAMES) - 1] = 1.0   # is_empty
                    continue
                f = _bin_features(e.pop[idx], mmi[idx])
                f += [torch.log1p(torch.tensor(float(len(idx)))),
                      torch.tensor(0.0)]
                nb = (torch.log1p(m.n_buildings[idx].sum())
                      if m.n_buildings is not None else torch.tensor(0.0))
                f += [nb]
                if buildings_by_mmi:
                    buildings = (m.n_buildings[idx]
                                 if m.n_buildings is not None else None)
                    f += _building_mmi_features(buildings, mmi[idx])
                rows.append(torch.stack(
                    [torch.as_tensor(x, dtype=torch.float32) for x in f]))
    return (torch.stack(rows) if rows
            else torch.zeros(0, len(feature_names)))


def multi_event_features(events, multi, avail, subset: str = "All",
                         buildings_by_mmi: bool = False) -> torch.Tensor:
    """Static features per event. `avail` (E_all, 3) marks which per-impact
    event totals exist (from data.multi_event_totals)."""
    from .data import IMPACT_TYPES
    rows = []
    for i, (e, m) in enumerate(zip(events, multi)):
        if subset != "All" and e.flag != subset:
            continue
        f = event_features(e)
        nb = (torch.log1p(m.n_buildings.sum()) if m.n_buildings is not None
              else torch.tensor(0.0))
        extra = torch.tensor([
            float(m.has_buildings), float(nb),
            *[float(avail[i, k]) for k in range(len(IMPACT_TYPES))],
            float(torch.log1p(torch.tensor(float(m.n_poly("displacement"))))),
            float(torch.log1p(torch.tensor(float(m.n_poly("buildDam"))))),
        ])
        parts = [f, extra]
        if buildings_by_mmi:
            parts.append(torch.stack(_building_mmi_features(m.n_buildings, _cell_mmi(e))))
        rows.append(torch.cat(parts))
    return torch.stack(rows)
