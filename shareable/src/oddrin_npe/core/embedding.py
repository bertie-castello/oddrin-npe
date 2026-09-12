"""Hierarchical permutation-invariant embedding of the observation vector.

Structure (matches the data's hierarchy):
  polygon level: [log-mortality, 11 static features]  -> MLP -> pool per event
  event level:   [pooled polygons, log-total, 13 static features] -> MLP
  global:        mean+max pool over events -> MLP -> context vector

Empty polygons (no cells; always log(10)) are dropped before pooling.
Static features and mortality channels are standardised with bank statistics
(set via `set_standardisation`).
"""
import torch
import torch.nn as nn

from .data import IMPACT_TYPES, Event
from .summaries import (all_event_features, all_polygon_features,
                        multi_event_features, multi_polygon_features)


def mlp(d_in, d_out, hidden, depth=2):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers += [nn.Linear(d, d_out)]
    return nn.Sequential(*layers)


class HierarchicalEmbedding(nn.Module):
    def __init__(self, events: list[Event], subset: str = "Train",
                 d_poly: int = 48, d_event: int = 64, d_out: int = 128,
                 hidden: int = 96, use_poly: bool = True, event_channels: int = 1):
        super().__init__()
        self.use_poly = use_poly
        self.event_channels = event_channels
        keep = [e for e in events if subset == "All" or e.flag == subset]
        self.n_events = len(keep)

        poly_feat = all_polygon_features(events, subset)     # (P, 11)
        event_feat = all_event_features(events, subset)      # (E, 13)
        poly_event, keep_poly = [], []
        for k, e in enumerate(keep):
            poly_event.append(torch.full((e.n_poly,), k, dtype=torch.long))
            keep_poly.append(~e.poly_empty)
        poly_event = torch.cat(poly_event)
        keep_poly = torch.cat(keep_poly)                     # drop empty polygons

        self.register_buffer("poly_feat", poly_feat[keep_poly])
        self.register_buffer("poly_event", poly_event[keep_poly])
        self.register_buffer("keep_poly", keep_poly)
        self.register_buffer("event_feat", event_feat)
        counts = torch.bincount(self.poly_event, minlength=self.n_events)
        self.register_buffer("poly_counts", counts.clamp_min(1).float())

        # standardisation buffers (identity until set)
        self.register_buffer("poly_x_mean", torch.zeros(int(keep_poly.sum())))
        self.register_buffer("poly_x_std", torch.ones(int(keep_poly.sum())))
        self.register_buffer("event_x_mean",
                             torch.zeros(self.n_events, event_channels))
        self.register_buffer("event_x_std",
                             torch.ones(self.n_events, event_channels))
        self.register_buffer("poly_feat_mean", poly_feat[keep_poly].mean(0))
        self.register_buffer("poly_feat_std", poly_feat[keep_poly].std(0).clamp_min(1e-6))
        self.register_buffer("event_feat_mean", event_feat.mean(0))
        self.register_buffer("event_feat_std", event_feat.std(0).clamp_min(1e-6))

        n_pf = poly_feat.shape[1]
        n_ef = event_feat.shape[1]
        self.poly_net = mlp(1 + n_pf, d_poly, hidden)
        ev_in = (2 * d_poly if use_poly else 0) + event_channels + n_ef
        self.event_net = mlp(ev_in, d_event, hidden)
        self.out_net = mlp(2 * d_event, d_out, hidden)
        self.d_out = d_out

    def set_standardisation(self, poly_x, event_x):
        """poly_x (N, P_all) BEFORE empty-drop; event_x (N, E) or (N, E, C)."""
        if poly_x is not None:
            px = poly_x[:, self.keep_poly]
            self.poly_x_mean.copy_(px.mean(0))
            self.poly_x_std.copy_(px.std(0).clamp_min(1e-6))
        if event_x.ndim == 2:
            event_x = event_x.unsqueeze(-1)
        self.event_x_mean.copy_(event_x.mean(0))
        self.event_x_std.copy_(event_x.std(0).clamp_min(1e-6))

    def event_tokens(self, poly_x, event_x):
        """Per-event embeddings (B, E, d_event) -- the layer just below the
        global pool.

        Split out of `forward` (which now calls it) so that a training
        objective can compare the DISTRIBUTION of event tokens between the bank
        and the real observation: events are exchangeable given their
        covariates, so their tokens are the closest thing this project has to
        the "many real datasets" that learned-robust-statistics methods assume.
        Pure refactor -- no new parameters, no change to the arithmetic, so
        every saved checkpoint keeps loading and scoring identically.
        """
        if event_x.ndim == 2:
            event_x = event_x.unsqueeze(-1)
        B = event_x.shape[0]
        ex = (event_x - self.event_x_mean) / self.event_x_std

        if self.use_poly:
            px = poly_x[:, self.keep_poly]
            px = (px - self.poly_x_mean) / self.poly_x_std
            pf = (self.poly_feat - self.poly_feat_mean) / self.poly_feat_std
            h = torch.cat([px.unsqueeze(-1), pf.unsqueeze(0).expand(B, -1, -1)],
                          dim=-1)
            h = self.poly_net(h)                              # (B, P, d_poly)
            d = h.shape[-1]
            idx = self.poly_event[None, :, None].expand(B, -1, d)
            mean_pool = torch.zeros(B, self.n_events, d, device=h.device)
            mean_pool.scatter_add_(1, idx, h)
            mean_pool = mean_pool / self.poly_counts[None, :, None]
            max_pool = torch.full((B, self.n_events, d), -1e9, device=h.device)
            max_pool.scatter_reduce_(1, idx, h, reduce="amax", include_self=True)
            ev_in = [mean_pool, max_pool]
        else:
            ev_in = []

        ef = (self.event_feat - self.event_feat_mean) / self.event_feat_std
        ev_in += [ex, ef.unsqueeze(0).expand(B, -1, -1)]
        return self.event_net(torch.cat(ev_in, dim=-1))       # (B, E, d_event)

    def forward(self, poly_x, event_x):
        """poly_x (B, P_all) log-poly-mortality (full vector incl. empty; may be
        None when use_poly=False), event_x (B, E) or (B, E, C) -> (B, d_out)."""
        he = self.event_tokens(poly_x, event_x)
        pooled = torch.cat([he.mean(dim=1), he.max(dim=1).values], dim=-1)
        return self.out_net(pooled)                           # (B, d_out)


MULTI_POOLING_ALIASES = {
    "pooled": "pooled_across_impacts",
    "mixed": "pooled_across_impacts",
    "pooled_across_impacts": "pooled_across_impacts",
    "separate": "per_impact",
    "per_impact": "per_impact",
}


class MultiEmbedding(nn.Module):
    """Hierarchical embedding for the multivariate observation (Phase 4).

    Same shape as HierarchicalEmbedding -- polygon MLP -> pool per event ->
    event MLP -> pool over events -- with typed multivariate observations.
    ``pooling`` makes the encoder comparison explicit:

      - a polygon token carries an impact-type one-hot alongside its value, so
        mortality / displacement / buildDam observations live in one
        permutation-invariant set rather than three parallel networks;
      - ``per_impact`` pools within each impact type and concatenates the three
        pooled vectors. ``pooled_across_impacts`` reproduces the original
        single event-level pool that performed well in the first Phase-4 run.
        The latter lets polygon count influence a channel's representation;
        retaining both makes that empirical trade-off directly testable;
      - tokens are kept only where the simulator can produce a value
        (`usable`): non-empty, and for buildDam on an event that has a
        building-exposure layer. The other columns are the constant log(10)
        in every simulation, so they carry no information about theta --
        conditioning on them would just feed the flow a degenerate dimension;
      - event_x has 3 channels (per-impact totals), masked by availability so
        that a channel absent from the real observation is also absent during
        training. Without that mask the flow would learn to read a totals
        channel that is zeroed at inference time.

    Deliberately a separate class rather than a generalisation of
    HierarchicalEmbedding: the parameter names of the existing class are baked
    into every saved univariate checkpoint.
    """

    def __init__(self, events, multi, avail, subset: str = "Train",
                 d_poly: int = 48, d_event: int = 64, d_out: int = 128,
                 hidden: int = 96, pooling: str = "per_impact",
                 buildings_by_mmi: bool = False):
        super().__init__()
        try:
            self.pooling = MULTI_POOLING_ALIASES[pooling]
        except KeyError as exc:
            choices = ", ".join(sorted(set(MULTI_POOLING_ALIASES.values())))
            raise ValueError(f"unknown multivariate pooling {pooling!r}; choose {choices}") from exc
        keep_ev = [i for i, e in enumerate(events)
                   if subset == "All" or e.flag == subset]
        self.n_events = len(keep_ev)
        self.n_impacts = len(IMPACT_TYPES)
        self.buildings_by_mmi = buildings_by_mmi

        poly_feat = multi_polygon_features(
            events, multi, subset, buildings_by_mmi=buildings_by_mmi,
        )
        event_feat = multi_event_features(
            events, multi, avail, subset, buildings_by_mmi=buildings_by_mmi,
        )

        poly_event, poly_impact, keep_poly = [], [], []
        for k, i in enumerate(keep_ev):
            m = multi[i]
            for j, ty in enumerate(IMPACT_TYPES):
                for o in m.of(ty):
                    poly_event.append(k)
                    poly_impact.append(j)
                    keep_poly.append(len(o.cell_idx) > 0
                                     and (m.has_buildings or ty != "buildDam"))
        poly_event = torch.tensor(poly_event, dtype=torch.long)
        poly_impact = torch.tensor(poly_impact, dtype=torch.long)
        keep_poly = torch.tensor(keep_poly, dtype=torch.bool)

        self.register_buffer("poly_feat", poly_feat[keep_poly])
        self.register_buffer("poly_event", poly_event[keep_poly])
        self.register_buffer("poly_onehot",
                             nn.functional.one_hot(poly_impact[keep_poly],
                                                   self.n_impacts).float())
        self.register_buffer("keep_poly", keep_poly)
        self.register_buffer("event_feat", event_feat)
        self.register_buffer("event_avail", avail[keep_ev].float())
        if self.pooling == "per_impact":
            # pooling slot = (event, impact) pair, so each channel pools separately
            poly_slot = poly_event * self.n_impacts + poly_impact
            self.register_buffer("poly_slot", poly_slot[keep_poly])
            n_slot = self.n_events * self.n_impacts
            counts = torch.bincount(self.poly_slot, minlength=n_slot)
            self.register_buffer("slot_counts", counts.clamp_min(1).float())
            # (E, K) 1 where that event has at least one usable polygon of that
            # impact -- empty slots must pool to 0, not to the max-pool sentinel
            self.register_buffer("slot_has", (counts > 0).float().view(
                self.n_events, self.n_impacts))
        else:
            # Historical Phase-4 encoder: all typed polygon tokens share one
            # event-level pool. Keep its state-dict names so the original
            # checkpoint remains loadable for controlled comparisons.
            counts = torch.bincount(self.poly_event, minlength=self.n_events)
            self.register_buffer("poly_counts", counts.clamp_min(1).float())

        n_keep = int(keep_poly.sum())
        self.register_buffer("poly_x_mean", torch.zeros(n_keep))
        self.register_buffer("poly_x_std", torch.ones(n_keep))
        self.register_buffer("event_x_mean",
                             torch.zeros(self.n_events, self.n_impacts))
        self.register_buffer("event_x_std",
                             torch.ones(self.n_events, self.n_impacts))
        self.register_buffer("poly_feat_mean", poly_feat[keep_poly].mean(0))
        self.register_buffer("poly_feat_std",
                             poly_feat[keep_poly].std(0).clamp_min(1e-6))
        self.register_buffer("event_feat_mean", event_feat.mean(0))
        self.register_buffer("event_feat_std",
                             event_feat.std(0).clamp_min(1e-6))

        self.poly_net = mlp(1 + self.n_impacts + poly_feat.shape[1], d_poly, hidden)
        pooled_width = (2 * self.n_impacts * d_poly
                        if self.pooling == "per_impact" else 2 * d_poly)
        self.event_net = mlp(pooled_width + self.n_impacts
                             + event_feat.shape[1], d_event, hidden)
        self.out_net = mlp(2 * d_event, d_out, hidden)
        self.d_out = d_out

    def _mask_events(self, event_x):
        return event_x * self.event_avail[None, :, :]

    def set_standardisation(self, poly_x, event_x):
        """poly_x (N, D_all) BEFORE the usable-drop; event_x (N, E, 3)."""
        px = poly_x[:, self.keep_poly]
        self.poly_x_mean.copy_(px.mean(0))
        self.poly_x_std.copy_(px.std(0).clamp_min(1e-6))
        ex = self._mask_events(event_x)
        self.event_x_mean.copy_(ex.mean(0))
        self.event_x_std.copy_(ex.std(0).clamp_min(1e-6))

    def forward(self, poly_x, event_x):
        """poly_x (B, D_all), event_x (B, E, 3) -> (B, d_out)."""
        B = event_x.shape[0]
        ex = (self._mask_events(event_x) - self.event_x_mean) / self.event_x_std

        px = poly_x[:, self.keep_poly]
        px = (px - self.poly_x_mean) / self.poly_x_std
        pf = (self.poly_feat - self.poly_feat_mean) / self.poly_feat_std
        h = torch.cat([px.unsqueeze(-1),
                       self.poly_onehot.unsqueeze(0).expand(B, -1, -1),
                       pf.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        h = self.poly_net(h)                                  # (B, D_keep, d_poly)
        d = h.shape[-1]
        K, E = self.n_impacts, self.n_events
        group = self.poly_slot if self.pooling == "per_impact" else self.poly_event
        n_group = E * K if self.pooling == "per_impact" else E
        counts = self.slot_counts if self.pooling == "per_impact" else self.poly_counts
        idx = group[None, :, None].expand(B, -1, d)
        mean_pool = torch.zeros(B, n_group, d, device=h.device, dtype=h.dtype)
        mean_pool.scatter_add_(1, idx, h)
        mean_pool = mean_pool / counts[None, :, None]
        max_pool = torch.full((B, n_group, d), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(1, idx, h, reduce="amax", include_self=True)
        if self.pooling == "per_impact":
            # empty (event, impact) slots: zero rather than the -1e9 sentinel
            has = self.slot_has.view(1, E * K, 1)
            mean_pool, max_pool = mean_pool * has, max_pool * has
            # (B, E, K*d) -- each impact keeps its own pooled block
            mean_pool = mean_pool.view(B, E, K * d)
            max_pool = max_pool.view(B, E, K * d)

        ef = (self.event_feat - self.event_feat_mean) / self.event_feat_std
        he = self.event_net(torch.cat(
            [mean_pool, max_pool, ex, ef.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        pooled = torch.cat([he.mean(dim=1), he.max(dim=1).values], dim=-1)
        return self.out_net(pooled)
