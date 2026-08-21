"""Regenerate an accepted RNPE posterior predictive on an explicit device.

This deliberately does not rerun denoising.  It is a recovery utility for a
completed, convergence-gated ``phase6_rnpe_direct`` posterior whose predictive
simulation was accidentally constructed on CPU before the simulator-device
fallback was made explicit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from _phase5 import Setup, finalize
from npe_oddrin.config import OUTPUT_DIR


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rnpe_direct_v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-pred", type=int, default=1000)
    args = ap.parse_args()

    posterior_path = OUTPUT_DIR / f"phase6_{args.name}_posterior.parquet"
    metrics_path = OUTPUT_DIR / f"phase6_{args.name}_metrics.txt"
    meta_path = OUTPUT_DIR / f"phase6_{args.name}_meta.json"
    if not posterior_path.exists() or not metrics_path.exists():
        raise SystemExit("accepted posterior and metrics are required before "
                         "predictive replay")

    # Preserve the RNPE-specific report preceding the posterior summaries.
    old_metrics = metrics_path.read_text()
    marker = "posterior means:\n"
    if marker not in old_metrics:
        raise SystemExit(f"{metrics_path.name} has no posterior-means marker")
    prefix = old_metrics.split(marker, 1)[0].rstrip("\n").splitlines()
    header = prefix[0] if prefix else ""
    extra_lines = prefix[1:]

    tensor = pd.read_parquet(posterior_path)["tensor"].tolist()
    posterior = torch.tensor(tensor, dtype=torch.float32)
    if posterior.ndim != 2 or not len(posterior):
        raise SystemExit(f"invalid posterior shape {tuple(posterior.shape)}")

    os.environ["ODDRIN_SIM_DEVICE"] = args.device
    setup = Setup(variant="base", load_bank=False)
    if str(setup.sim.device) != str(torch.device(args.device)):
        raise SystemExit(f"requested {args.device}, got {setup.sim.device}")
    print(f"replaying {len(posterior)} accepted posterior draws; "
          f"predictive simulator device: {setup.sim.device}", flush=True)
    metrics = finalize(args.name, posterior, setup, phase="6",
                       n_pred=args.n_pred, header=header,
                       extra_lines=extra_lines)

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["predictive_device"] = str(setup.sim.device)
        meta["metrics"] = {k: float(v) for k, v in metrics.items()}
        meta_path.write_text(json.dumps(meta, indent=2))
    print(f"CUDA predictive replay complete: {metrics_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
