"""Data loading for the ODDRIN mortality NPE.

Loads the feather/JSON exports configured by ``ODDRIN_DATA_DIR`` (default:
``data/processed/oddrin``) into torch tensors,
with the *verified* index conventions:

  - `subnatImpacts.json` and `exposed_cells.json` have 171 entries indexed by
    1-based event id (entry for event 126 is an empty placeholder).
  - `impact_all` has 170 rows, one per real event, in the R export's file
    order (NOT sorted by event id).
  - `grid_metadata.feather` rows align with `impact_all` rows (verified:
    max exposed-cell index <= ncol*nrow holds for all 170 events under this
    mapping and fails for ~80 events under the `event_id - 1` mapping used by
    the original scripts).

Event ordering used throughout this project: Train files (os.listdir order),
then Test files - the same ordering as the original scripts, so saved
baseline predictive samples stay comparable.
"""
import json
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from .config import CACHE_DIR, DATA_DIR, LOG_OFFSET

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas.io.feather_format")

COVARIATES = ["PDens", "SHDI", "GNIc", "Vs30", "EQFreq"]


@dataclass
class Event:
    event_id: int                 # 1-based id from the file name suffix
    name: str                     # e.g. 'EQ20110222NZL_2'
    flag: str                     # 'Train' | 'Test'
    pop: torch.Tensor             # (J,) fractional WorldPop population
    covs: torch.Tensor            # (J, 5) standardised [PDens, SHDI, GNIc, Vs30, EQFreq]
    haz_mmi: torch.Tensor         # (J, H) ShakeMap MMI, NaN where not covered
    night: torch.Tensor           # (H,) standardised night flag
    first_haz: torch.Tensor       # (H,) standardised first-hazard flag
    first_haz_night: torch.Tensor # (H,) standardised night*first interaction
    exposed_idx: torch.Tensor     # (J,) 0-based indices into the full nrow*ncol grid
    nrow: int
    ncol: int
    total_mort: float             # observed total mortality
    poly_obs: torch.Tensor        # (P,) observed mortality per polygon
    poly_cell_idx: list = field(default_factory=list)  # P lists of 0-based indices into 0..J-1
    poly_empty: torch.Tensor = None  # (P,) bool, True if polygon has no cells

    @property
    def n_cells(self):
        return self.pop.shape[0]

    @property
    def n_haz(self):
        return self.haz_mmi.shape[1]

    @property
    def n_poly(self):
        return self.poly_obs.shape[0]

    def polygon_matrix(self) -> torch.Tensor:
        """Sparse (P, J) 0/1 aggregation matrix mapping cells to polygons."""
        rows, cols = [], []
        for p, idx in enumerate(self.poly_cell_idx):
            rows.extend([p] * len(idx))
            cols.extend(idx)
        i = torch.tensor([rows, cols], dtype=torch.long)
        v = torch.ones(len(rows))
        return torch.sparse_coo_tensor(i, v, (self.n_poly, self.n_cells)).coalesce()


def _event_files():
    train = sorted(os.listdir(DATA_DIR / "Train"))
    test = sorted(os.listdir(DATA_DIR / "Test"))
    # os.listdir order is what the original scripts used; sort for reproducibility
    return [("Train/" + f, "Train") for f in train] + [("Test/" + f, "Test") for f in test]


def load_events(dtype=torch.float32) -> list[Event]:
    """Load all 170 events (Train first, then Test)."""
    with open(DATA_DIR / "subnatImpacts.json") as f:
        subnat = json.load(f)
    with open(DATA_DIR / "exposed_cells.json") as f:
        exposed = json.load(f)
    impact_all = pd.read_feather(DATA_DIR / "impact_all")
    grid_meta = pd.read_feather(DATA_DIR / "grid_metadata.feather")

    # verified mapping: grid_metadata row k <-> impact_all row k (event id order of the export)
    eid_to_gridrow = {int(e): k for k, e in enumerate(impact_all["event_i"])}
    eid_to_mort = dict(zip(impact_all["event_i"].astype(int), impact_all["mort"].astype(float)))

    events = []
    for relpath, flag in _event_files():
        name = os.path.basename(relpath)
        eid = int(re.findall(r"\d+", name)[-1])
        df = pd.read_feather(DATA_DIR / relpath)
        hz = pd.read_feather(DATA_DIR / "hazinfo" / relpath)

        haz_cols = [c for c in df.columns if c.startswith("hazMean")]
        gm = grid_meta.iloc[eid_to_gridrow[eid]]

        exp_idx = np.asarray(exposed[eid - 1], dtype=np.int64) - 1  # 1-based -> 0-based
        assert len(exp_idx) == len(df), f"{name}: exposed_cells length mismatch"
        assert exp_idx.max() < int(gm.ncol) * int(gm.nrow), f"{name}: grid mapping violated"

        entry = subnat[eid - 1]
        assert entry.get("event_id") == eid, f"{name}: subnatImpacts id mismatch"
        polys = entry["polygons"]
        poly_obs = torch.tensor([float(p["observed"]) for p in polys], dtype=dtype)
        poly_cell_idx, poly_empty = [], []
        for p in polys:
            idx = p["polygon_indexes"]
            idx = [idx] if isinstance(idx, int) else list(idx)
            poly_cell_idx.append(torch.tensor(idx, dtype=torch.long) - 1)  # 1-based -> 0-based
            poly_empty.append(len(idx) == 0)

        events.append(Event(
            event_id=eid,
            name=name,
            flag=flag,
            pop=torch.tensor(df["Population"].to_numpy(), dtype=dtype),
            covs=torch.tensor(df[COVARIATES].to_numpy(), dtype=dtype),
            haz_mmi=torch.tensor(df[haz_cols].to_numpy(), dtype=dtype),
            night=torch.tensor(hz["night"].to_numpy(), dtype=dtype),
            first_haz=torch.tensor(hz["first_haz"].to_numpy(), dtype=dtype),
            first_haz_night=torch.tensor(hz["first_haz_night"].to_numpy(), dtype=dtype),
            exposed_idx=torch.tensor(exp_idx),
            nrow=int(gm.nrow),
            ncol=int(gm.ncol),
            total_mort=eid_to_mort[eid],
            poly_obs=poly_obs,
            poly_cell_idx=poly_cell_idx,
            poly_empty=torch.tensor(poly_empty),
        ))
    return events


def load_events_cached() -> list[Event]:
    cache = CACHE_DIR / "events.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    events = load_events()
    torch.save(events, cache)
    return events


# --- Observation vectors ------------------------------------------------------

def observed_vectors(events):
    """Return (log_total (E,), log_poly (sum_P,), poly_event_index (sum_P,),
    poly_empty_mask (sum_P,), train_mask_events (E,), train_mask_poly (sum_P,))
    on the log(y+10) scale, in the project event order."""
    log_total = torch.log(torch.tensor([e.total_mort for e in events]) + LOG_OFFSET)
    log_poly, ev_idx, empty, tr_poly = [], [], [], []
    for i, e in enumerate(events):
        log_poly.append(torch.log(e.poly_obs + LOG_OFFSET))
        ev_idx.append(torch.full((e.n_poly,), i, dtype=torch.long))
        empty.append(e.poly_empty)
        tr_poly.append(torch.full((e.n_poly,), e.flag == "Train", dtype=torch.bool))
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    return (log_total, torch.cat(log_poly), torch.cat(ev_idx),
            torch.cat(empty), train_ev, torch.cat(tr_poly))


# --- Multivariate impacts (mortality / displacement / buildDam) ---------------
# Loaded from the files written by scripts/export_multivariate.R. Purely
# additive: `Event` and the mortality path above are untouched, so cached
# events.pt and every existing script keep working.
#
# Verified at export time (outputs/export_mv_check.txt): the mortality
# polygons in impactsMV.json reproduce subnatImpacts.json for all 170 events,
# so the displacement/buildDam polygons -- built by the same code path -- use
# the same 1-based cell indexing into each event's exported rows.

IMPACT_TYPES = ("mortality", "displacement", "buildDam")


@dataclass
class ImpactObs:
    """One observed impact for one polygon of one event."""
    impact: str                   # 'mortality' | 'displacement' | 'buildDam'
    polygon_id: str
    observed: float
    qualifier: str | None         # 'total', 'at least', ... (unused by ODDRIN's score)
    inferred: bool                # True where the value was imputed, not reported
    build_type: str | None        # 'Houses' | 'Buildings' | ... (buildDam only)
    cell_idx: torch.Tensor        # (n,) 0-based indices into the event's cells


@dataclass
class MultiImpact:
    """All impact observations for one event, plus its building exposure."""
    event_id: int
    name: str
    flag: str
    n_cells: int
    aligned: bool                 # False => cell indices unusable (EQ20130409IRN_6)
    has_buildings: bool
    obs: list                     # list[ImpactObs], grouped by IMPACT_TYPES order
    n_buildings: torch.Tensor | None   # (J,) per-cell building counts, or None

    def of(self, impact: str) -> list:
        return [o for o in self.obs if o.impact == impact]

    def n_poly(self, impact: str) -> int:
        return len(self.of(impact))

    def polygon_matrix(self, impact: str) -> torch.Tensor:
        """Sparse (P, J) 0/1 aggregation matrix for one impact type."""
        rows, cols = [], []
        sel = self.of(impact)
        for p, o in enumerate(sel):
            rows.extend([p] * len(o.cell_idx))
            cols.extend(o.cell_idx.tolist())
        i = torch.tensor([rows, cols], dtype=torch.long)
        v = torch.ones(len(rows))
        return torch.sparse_coo_tensor(i, v, (len(sel), self.n_cells)).coalesce()


def load_multi_impacts(events, dtype=torch.float32) -> list[MultiImpact]:
    """Load impactsMV.json + nBuildings.feather, aligned with `events` order."""
    with open(DATA_DIR / "impactsMV.json") as f:
        mv = json.load(f)
    nb = pd.read_feather(DATA_DIR / "nBuildings.feather")
    nb_by_event = {int(k): torch.tensor(g["nBuildings"].to_numpy(), dtype=dtype)
                   for k, g in nb.groupby("event_i")}

    out = []
    for e in events:
        entry = mv[e.event_id - 1]
        assert entry and entry["event_id"] == e.event_id, f"{e.name}: impactsMV id mismatch"
        assert entry["n_cells"] == e.n_cells, f"{e.name}: cell count mismatch"
        obs = []
        for impact in IMPACT_TYPES:               # stable, type-grouped order
            for p in entry["polygons"]:
                if p["impact"] != impact:
                    continue
                idx = p["polygon_indexes"]
                idx = [idx] if isinstance(idx, int) else list(idx)
                idx = torch.tensor(idx, dtype=torch.long) - 1      # 1-based -> 0-based
                assert len(idx) == 0 or (idx.min() >= 0 and idx.max() < e.n_cells), \
                    f"{e.name}: {impact} polygon index out of range"
                obs.append(ImpactObs(
                    impact=impact, polygon_id=str(p["polygon_id"]),
                    observed=float(p["observed"]), qualifier=p.get("qualifier"),
                    inferred=bool(p.get("inferred")) if p.get("inferred") is not None else False,
                    build_type=p.get("build_type"), cell_idx=idx))
        has_b = bool(entry["has_nBuildings"])
        pop_b = nb_by_event.get(e.event_id) if has_b else None
        if pop_b is not None:
            assert len(pop_b) == e.n_cells, f"{e.name}: nBuildings length mismatch"
        out.append(MultiImpact(
            event_id=e.event_id, name=e.name, flag=e.flag, n_cells=e.n_cells,
            aligned=bool(entry["aligned"]), has_buildings=has_b, obs=obs,
            n_buildings=pop_b))
    return out


def load_multi_impacts_cached(events=None) -> list[MultiImpact]:
    cache = CACHE_DIR / "multi_impacts.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    mi = load_multi_impacts(events if events is not None else load_events_cached())
    torch.save(mi, cache)
    return mi


def multi_observed_vectors(multi, impacts=IMPACT_TYPES):
    """Stack every polygon observation across events on the log(y+10) scale.

    Column order: event (project order) -> impact type (IMPACT_TYPES order) ->
    polygon (file order); the simulator must emit columns in the same order.

    Returns a dict with (D,) tensors:
      log_obs, event_index, impact_index, empty (no cells), usable
      (observable in principle: buildDam needs the nBuildings layer), train.
    """
    log_obs, ev_idx, im_idx, empty, usable, train = [], [], [], [], [], []
    for i, m in enumerate(multi):
        for k, impact in enumerate(impacts):
            for o in m.of(impact):
                log_obs.append(o.observed)
                ev_idx.append(i)
                im_idx.append(k)
                empty.append(len(o.cell_idx) == 0)
                usable.append(len(o.cell_idx) > 0
                              and (m.has_buildings or impact != "buildDam"))
                train.append(m.flag == "Train")
    t = lambda v, d: torch.tensor(v, dtype=d)
    return {"log_obs": torch.log(t(log_obs, torch.float32) + LOG_OFFSET),
            "event_index": t(ev_idx, torch.long),
            "impact_index": t(im_idx, torch.long),
            "empty": t(empty, torch.bool),
            "usable": t(usable, torch.bool),
            "train": t(train, torch.bool)}


def multi_event_totals(events, multi=None, impacts=IMPACT_TYPES):
    """Per-event totals per impact from impact_totals_mv.feather (ODDRIN's
    retrieveTotalImpact: 'total' polygon if present, else the sum over
    non-overlapping polygons covering >90% of the exposed area).

    Returns (log_total (E, K), available (E, K) bool) on the log(y+10) scale;
    unavailable entries are 0 in log_total and False in `available`.

    Pass `multi` to get *usable* availability rather than mere existence: 73 of
    the 126 observed buildDam totals sit on events with no nBuildings layer,
    where the simulator can only ever emit 0. Conditioning on such a dimension
    feeds the flow an observation the simulator cannot reproduce at any theta
    -- the same degenerate case the polygon-level `usable` mask excludes -- so
    every consumer that compares simulations to observations should pass it.
    """
    df = pd.read_feather(DATA_DIR / "impact_totals_mv.feather")
    lookup = {(int(r.event_i), r.impact): float(r.observed) for r in df.itertuples()}
    E, K = len(events), len(impacts)
    tot = torch.zeros(E, K)
    avail = torch.zeros(E, K, dtype=torch.bool)
    for i, e in enumerate(events):
        for k, impact in enumerate(impacts):
            v = lookup.get((e.event_id, impact))
            if v is None:
                continue
            if (multi is not None and impact == "buildDam"
                    and not multi[i].has_buildings):
                continue
            tot[i, k] = float(np.log(v + LOG_OFFSET))
            avail[i, k] = True
    return tot, avail
