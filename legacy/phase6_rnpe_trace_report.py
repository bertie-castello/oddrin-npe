"""Turn compact failed-RNPE traces into causal mixing diagnostics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from npe_oddrin.rnpe import ess, split_rhat


def quantiles(x, p=(0.0, 0.1, 0.5, 0.9, 1.0)):
    x = torch.as_tensor(x, dtype=torch.float64).flatten()
    return [float(v) for v in torch.quantile(
        x, torch.tensor(p, dtype=torch.float64))]


def finite_max(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return float(torch.nan_to_num(x, nan=-torch.inf).max())


def finite_min(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return float(torch.nan_to_num(x, nan=torch.inf).min())


def lag1(x):
    """Per-coordinate lag-one correlation after centring each chain."""
    x = torch.as_tensor(x, dtype=torch.float64)
    a, b = x[:, :-1], x[:, 1:]
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    num = (a * b).sum((0, 1))
    den = ((a.square().sum((0, 1))
            * b.square().sum((0, 1))).sqrt().clamp_min(1e-30))
    return num / den


def event_name(label: str) -> str:
    """Recover the event identifier shared by total/polygon trace labels."""
    value = label.split(":", 1)[1] if ":" in label else label
    return value.split("[", 1)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    d = torch.load(args.trace, weights_only=True)
    s = d["s_chains"].to(torch.float64)
    z = d["z_resp_chains"].to(torch.float64)
    lp = d["log_prob"].to(torch.float64)
    n = s.shape[1]
    prefixes = sorted({k for k in (100, 200, 300, 600, 1200, 2400, n)
                       if 4 <= k <= n})
    prefix_rows = []
    for k in prefixes:
        sr, se = split_rhat(s[:, :k]), ess(s[:, :k])
        zr, ze = split_rhat(z[:, :k]), ess(z[:, :k])
        prefix_rows.append({
            "draws": k,
            "clean_rhat_max": finite_max(sr),
            "clean_ess_min": finite_min(se),
            "responsibility_rhat_max": finite_max(zr),
            "responsibility_ess_min": finite_min(ze),
            "log_prob_rhat": float(split_rhat(lp[:, :k])),
            "log_prob_ess": float(ess(lp[:, :k])),
        })

    sr, se = split_rhat(s), ess(s)
    zr, ze = split_rhat(z), ess(z)
    sl1, zl1 = lag1(s), lag1(z)
    hard = z > 0.5
    switches = (hard[:, 1:] != hard[:, :-1]).sum(1)
    rows = []
    for j, (idx, label) in enumerate(zip(d["indices"],
                                         d["coordinate_labels"])):
        rows.append({
            "index": int(idx),
            "label": label,
            "clean_rhat": float(sr[j]),
            "clean_ess": float(se[j]),
            "responsibility_rhat": float(zr[j]),
            "responsibility_ess": float(ze[j]),
            "clean_lag1": float(sl1[j]),
            "responsibility_lag1": float(zl1[j]),
            "responsibility_mean": float(z[:, :, j].mean()),
            "hard_switches_per_chain_quantiles": quantiles(switches[:, j]),
            "clean_chain_mean_quantiles": quantiles(s[:, :, j].mean(1)),
            "responsibility_chain_mean_quantiles": quantiles(
                z[:, :, j].mean(1)),
        })
    groups = {}
    for j, label in enumerate(d["coordinate_labels"]):
        groups.setdefault(event_name(label), []).append(j)
    event_rows = []
    for name, columns in groups.items():
        if len(columns) < 2:
            continue
        block = hard[:, :, columns]
        slab_count = block.sum(-1).to(torch.float64)
        assignment_switches = (block[:, 1:] != block[:, :-1]).any(-1).sum(1)
        count_switches = (slab_count[:, 1:] != slab_count[:, :-1]).sum(1)
        count_values = torch.arange(len(columns) + 1)
        count_mass = [(slab_count == value).to(torch.float64).mean().item()
                      for value in count_values]
        # A compact bit encoding is exact only while it fits in int64.  Large
        # JPN/PHL blocks can exceed 100 coordinates; do not silently overflow
        # and report a false number of assignments for those traces.
        unique_assignments = None
        if len(columns) <= 62:
            encoded = (block.to(torch.int64)
                       * (2 ** torch.arange(len(columns), dtype=torch.int64))) \
                .sum(-1)
            unique_assignments = int(torch.unique(encoded).numel())
        event_rows.append({
            "event": name,
            "coordinates_saved": len(columns),
            "indices": [int(d["indices"][j]) for j in columns],
            "slab_count_rhat": float(split_rhat(slab_count)),
            "slab_count_ess": float(ess(slab_count)),
            "slab_count_mean": float(slab_count.mean()),
            "slab_count_chain_mean_quantiles": quantiles(
                slab_count.mean(1)),
            "slab_count_probability": count_mass,
            "assignment_switches_per_chain_quantiles": quantiles(
                assignment_switches),
            "slab_count_switches_per_chain_quantiles": quantiles(
                count_switches),
            "unique_saved_assignments": unique_assignments,
        })
    report = {
        "source": str(args.trace),
        "chains": int(s.shape[0]),
        "draws": n,
        "coordinates": int(s.shape[2]),
        "prefix_diagnostics": prefix_rows,
        "coordinate_diagnostics": rows,
        "event_assignment_diagnostics": event_rows,
    }
    output = args.output or args.trace.with_name(
        args.trace.stem + "_report.json")
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["prefix_diagnostics"], indent=2))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
