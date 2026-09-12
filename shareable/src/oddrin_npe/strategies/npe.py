"""Single-round NPE: hierarchical embedding + conditional NSF, trained by
maximum likelihood on prior-predictive simulations (no sequential rounds, no
leakage corrections -- the flow lives on the transformed, unbounded space).
"""
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.torch_version import TorchVersion

from ..core.config import CACHE_DIR, N_PARAMS, resolve_train_device
from ..core.embedding import HierarchicalEmbedding
from ..core.flows import NSF, ParamTransform


def _device():
    """CUDA > MPS > CPU (override with ODDRIN_TRAIN_DEVICE). srflow.py imports
    this, so all NPE-family training follows the same choice."""
    return resolve_train_device()


class NPEModel(nn.Module):
    def __init__(self, events, subset="Train", use_poly=True,
                 d_ctx=128, n_layers=8, n_bins=8, hidden=128,
                 dim=N_PARAMS, transform: ParamTransform | None = None,
                 event_channels=1, embedding: nn.Module | None = None):
        """`embedding` overrides the default HierarchicalEmbedding -- pass a
        MultiEmbedding for the 19-parameter joint model. Left as None the
        behaviour (and the state-dict keys) are exactly as before, so the
        saved univariate checkpoints keep loading."""
        super().__init__()
        self.embedding = embedding if embedding is not None else \
            HierarchicalEmbedding(events, subset=subset, d_out=d_ctx,
                                  use_poly=use_poly,
                                  event_channels=event_channels)
        self.flow = NSF(dim=dim, ctx_dim=d_ctx, n_layers=n_layers,
                        n_bins=n_bins, hidden=hidden, transform=transform)
        self.subset = subset
        self.use_poly = use_poly
        self.is_multi = embedding is not None
        self.hparams = {"d_ctx": d_ctx, "n_layers": n_layers,
                        "n_bins": n_bins, "hidden": hidden, "dim": dim,
                        "event_channels": event_channels}

    def log_prob(self, theta, poly_x, event_x):
        ctx = self.embedding(poly_x, event_x)
        return self.flow.log_prob(theta, ctx)

    @torch.no_grad()
    def sample(self, n, poly_x_o, event_x_o, batch=2000):
        """Posterior samples for one observation (1, P)/(1, E) -> (n, 12)."""
        ctx = self.embedding(poly_x_o, event_x_o)[0]
        out = []
        for k in range(0, n, batch):
            out.append(self.flow.sample(min(batch, n - k), ctx))
        return torch.cat(out)


def train_npe(model: NPEModel, theta, poly_x, event_x, *,
              val_frac=0.1, batch_size=512, lr=5e-4, max_epochs=300,
              patience=20, seed=0, verbose=True, log_every=5):
    """Train in place; returns history dict. Tensors are full bank arrays."""
    torch.manual_seed(seed)
    dev = _device()
    n = theta.shape[0]
    n_val = int(n * val_frac)
    perm = torch.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Fit preprocessing on the training partition only.  Using the full bank
    # leaked validation-set moments into both the embedding and transformed
    # parameter normalisation, making early-stopping losses mildly optimistic.
    poly_tr_std = poly_x[tr_idx] if poly_x is not None else None
    model.embedding.set_standardisation(poly_tr_std, event_x[tr_idx])
    z, _ = model.flow.transform.forward(theta)
    model.flow.set_standardisation(z[tr_idx])

    model.to(dev)
    theta_d = theta.to(dev)
    poly_d = poly_x.to(dev) if poly_x is not None else None
    event_d = event_x.to(dev)

    def _pd(b):
        return poly_d[b] if poly_d is not None else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)

    best_val, best_state, bad = torch.inf, None, 0
    hist = {"train": [], "val": []}
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        idx = tr_idx[torch.randperm(len(tr_idx))]
        tot, nb = 0.0, 0
        for k in range(0, len(idx), batch_size):
            b = idx[k: k + batch_size].to(dev)
            loss = -model.log_prob(theta_d[b], _pd(b), event_d[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
            nb += len(b)
        train_loss = tot / nb

        model.eval()
        with torch.no_grad():
            vl, nv = 0.0, 0
            for k in range(0, n_val, 4096):
                b = val_idx[k: k + 4096].to(dev)
                vl += -model.log_prob(theta_d[b], _pd(b), event_d[b]).mean().item() * len(b)
                nv += len(b)
            val_loss = vl / max(nv, 1)
        sched.step(val_loss)
        hist["train"].append(train_loss)
        hist["val"].append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f} "
                  f"(best {best_val:.4f}, bad {bad})  [{time.time()-t0:.1f}s]",
                  flush=True)
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()
    hist["best_val"] = best_val
    return hist


def _checkpoint_payload(model: NPEModel, meta: dict | None = None) -> dict:
    tr = model.flow.transform
    bounds = {int(i): (tr.lo[i].item(), tr.hi[i].item())
              for i in torch.where(tr.is_unif)[0]}
    embedding_config = {}
    if hasattr(model.embedding, "pooling"):
        embedding_config["pooling"] = model.embedding.pooling
    if hasattr(model.embedding, "buildings_by_mmi"):
        embedding_config["buildings_by_mmi"] = model.embedding.buildings_by_mmi
    return {"state": model.state_dict(),
            "subset": model.subset, "use_poly": model.use_poly,
            "hparams": model.hparams, "bounds": bounds,
            "multi": getattr(model, "is_multi", False),
            "embedding_config": embedding_config,
            "meta": meta or {}}


def save_model(model: NPEModel, name: str | None = None,
               meta: dict | None = None, *, path: str | Path | None = None):
    """Save a checkpoint under the cache name or at an explicit run path.

    ``path`` is used by reproducible benchmark runs so checkpoints stay beside
    their metrics. The historical ``save_model(model, name, meta)`` API is
    retained unchanged.
    """
    if path is None:
        if not name:
            raise ValueError("provide either name or path")
        path = CACHE_DIR / f"{name}.pt"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint_payload(model, meta), destination)
    return destination


def load_model(events, name: str | None = None, *,
               path: str | Path | None = None, multi=None) -> NPEModel:
    """Load a named cache checkpoint or an explicit benchmark checkpoint.

    Checkpoints written before pooling metadata was added are detected from
    their state-dict buffers. This makes both historical multivariate encoder
    layouts loadable without renaming or converting the artifacts.
    """
    if path is None:
        if not name:
            raise ValueError("provide either name or path")
        path = CACHE_DIR / f"{name}.pt"
    # Reproducibility metadata records ``torch.__version__``.  Recent PyTorch
    # releases represent that value as ``TorchVersion`` rather than a plain
    # string, so explicitly allow this inert built-in while retaining the
    # safer weights-only loader for the rest of the checkpoint.
    with torch.serialization.safe_globals([TorchVersion]):
        ckpt = torch.load(Path(path), weights_only=True)
    tr = ParamTransform(ckpt["hparams"]["dim"], ckpt["bounds"])
    emb = None
    if ckpt.get("multi"):          # absent in every pre-Phase-4 checkpoint
        from ..core.data import load_multi_impacts_cached, multi_event_totals
        from ..core.embedding import MultiEmbedding
        if multi is None:
            multi = load_multi_impacts_cached(events)
        _, avail = multi_event_totals(events, multi)
        state = ckpt["state"]
        pooling = ckpt.get("embedding_config", {}).get("pooling")
        if pooling is None:
            pooling = (
                "pooled_across_impacts"
                if "embedding.poly_counts" in state
                and "embedding.poly_slot" not in state
                else "per_impact"
            )
        emb = MultiEmbedding(events, multi, avail, subset=ckpt["subset"],
                             d_out=ckpt["hparams"]["d_ctx"], pooling=pooling,
                             buildings_by_mmi=ckpt.get(
                                 "embedding_config", {}
                             ).get("buildings_by_mmi", False))
    model = NPEModel(events, subset=ckpt["subset"], use_poly=ckpt["use_poly"],
                     transform=tr, embedding=emb, **ckpt["hparams"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model
