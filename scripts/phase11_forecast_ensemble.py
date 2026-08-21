"""Build an outcome-blind equal-weight ensemble of saved NPE forecasts.

The member weights are fixed at 1/K and no observation is loaded.  Each input
must be the project's one-vector-per-row predictive Parquet (or an ordinary
numeric draw-by-observation Parquet).  The script takes the same number of
draws from every member, using a deterministic evenly-spaced subsample only
when their saved ensemble sizes differ, then round-robin interleaves members.
Every complete K-row block therefore has exactly one draw from each of K
members, not merely the full file.  This is a deep ensemble over independently
trained amortised posteriors; it reduces neural/amortisation variance but does
not change the scientific simulator.

Example
-------
python scripts/phase11_forecast_ensemble.py \
  --member s31=outputs/phase2_npe_student_s31_predictive_poly.parquet,outputs/phase2_npe_student_s31_predictive_total.parquet \
  --member s32=outputs/phase2_npe_student_s32_predictive_poly.parquet,outputs/phase2_npe_student_s32_predictive_total.parquet \
  --output-prefix outputs/phase11_npe_student_ensemble_s31_s32
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"empty predictive file: {path}")
    if frame.shape[1] == 1:
        cells = frame.iloc[:, 0].tolist()
        if all(isinstance(x, (list, tuple, np.ndarray)) for x in cells):
            sizes = {np.asarray(x).size for x in cells}
            if len(sizes) != 1:
                raise ValueError(f"ragged predictive rows: {path}")
            array = np.stack(
                [np.asarray(x, dtype=np.float32).reshape(-1) for x in cells])
        else:
            array = frame.to_numpy(dtype=np.float32)
    else:
        array = frame.to_numpy(dtype=np.float32)
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"expected draw-by-observation matrix: {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite predictive values: {path}")
    return array


def _source_metadata(poly_path: Path, total_path: Path,
                     poly_hash: str, total_hash: str) -> dict | None:
    """Validate a Phase-style sibling metadata file when one is available."""

    ps, ts = str(poly_path), str(total_path)
    p_suffix, t_suffix = "_predictive_poly.parquet", "_predictive_total.parquet"
    if not ps.endswith(p_suffix) or not ts.endswith(t_suffix):
        return None
    p_prefix, t_prefix = ps[:-len(p_suffix)], ts[:-len(t_suffix)]
    if Path(p_prefix).resolve() != Path(t_prefix).resolve():
        raise ValueError("polygon/total filenames do not share one model prefix")
    meta_path = Path(p_prefix + "_meta.json")
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    recorded_poly = meta.get("predictive_poly", {}).get("sha256")
    recorded_total = meta.get("predictive_total", {}).get("sha256")
    if recorded_poly is not None and recorded_poly != poly_hash:
        raise ValueError(f"source metadata hash mismatch for {poly_path}")
    if recorded_total is not None and recorded_total != total_hash:
        raise ValueError(f"source metadata hash mismatch for {total_path}")
    return {
        "path": str(meta_path), "sha256": _hash(meta_path),
        "data_layout_sha256": meta.get("data_layout_sha256"),
        "replicate_seed": meta.get("replicate_seed"),
        "seeds": meta.get("seeds"),
    }


def _parse(values: list[str]):
    members = []
    for value in values:
        if "=" not in value:
            raise ValueError("--member must be LABEL=POLY_PARQUET,TOTAL_PARQUET")
        label, files = value.split("=", 1)
        paths = files.split(",")
        if not label.strip() or len(paths) != 2:
            raise ValueError("--member must be LABEL=POLY_PARQUET,TOTAL_PARQUET")
        poly, total = (Path(x.strip()).expanduser() for x in paths)
        if not poly.exists() or not total.exists():
            raise FileNotFoundError(f"missing member files for {label!r}")
        if poly.resolve() == total.resolve():
            raise ValueError(f"polygon and total files are identical for {label!r}")
        members.append((label.strip(), poly, total))
    labels = [member[0] for member in members]
    if len(set(labels)) != len(labels):
        raise ValueError("member labels must be unique")
    if len(members) < 2:
        raise ValueError("deep ensemble needs at least two members")
    all_paths = [path.resolve() for _, poly, total in members
                 for path in (poly, total)]
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("a predictive input file was reused across members")
    return members


def _indices(n: int, keep: int) -> np.ndarray:
    if n == keep:
        return np.arange(n)
    # Midpoints of equal-width bins: deterministic and covers the full saved
    # ensemble without selecting on observations or scores.
    return np.floor((np.arange(keep) + 0.5) * n / keep).astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--member", action="append", default=[],
        help="LABEL=POLY_PARQUET,TOTAL_PARQUET; repeat for every member")
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    members = _parse(args.member)

    loaded = []
    for label, poly_path, total_path in members:
        poly, total = _load(poly_path), _load(total_path)
        if len(poly) != len(total):
            raise ValueError(f"polygon/total draw counts differ for {label}")
        poly_hash, total_hash = _hash(poly_path), _hash(total_path)
        source_meta = _source_metadata(
            poly_path, total_path, poly_hash, total_hash)
        loaded.append((label, poly_path, total_path, poly, total,
                       poly_hash, total_hash, source_meta))
    if len({value[3].shape[1] for value in loaded}) != 1:
        raise ValueError("member polygon dimensions differ")
    if len({value[4].shape[1] for value in loaded}) != 1:
        raise ValueError("member total dimensions differ")
    # A copied file under a new label is still the same forecast and would
    # silently double its scientific weight.  Distinct paths alone are not
    # sufficient provenance for a deep ensemble.
    if len({value[5] for value in loaded}) != len(loaded):
        raise ValueError("two members have identical polygon forecast content")
    if len({value[6] for value in loaded}) != len(loaded):
        raise ValueError("two members have identical total forecast content")
    layouts = {value[7]["data_layout_sha256"] for value in loaded
               if value[7] is not None
               and value[7]["data_layout_sha256"] is not None}
    if len(layouts) > 1:
        raise ValueError("member metadata report different event/polygon layouts")
    replicate_seeds = [value[7]["replicate_seed"] for value in loaded
                       if value[7] is not None
                       and value[7]["replicate_seed"] is not None]
    if len(set(replicate_seeds)) != len(replicate_seeds):
        raise ValueError("member metadata repeat a training replicate seed")

    keep = min(len(value[3]) for value in loaded)
    if keep < 2:
        raise ValueError("each member needs at least two saved draws")
    poly_out, total_out, records = [], [], []
    for (label, poly_path, total_path, poly, total,
         poly_hash, total_hash, source_meta) in loaded:
        index = _indices(len(poly), keep)
        poly_out.append(poly[index])
        total_out.append(total[index])
        records.append({
            "label": label,
            "poly_path": str(poly_path), "poly_sha256": poly_hash,
            "total_path": str(total_path), "total_sha256": total_hash,
            "available_draws": int(len(poly)), "used_draws": int(keep),
            "subsample_index_sha256": hashlib.sha256(
                index.astype(np.int64).tobytes()).hexdigest(),
            "weight": 1.0 / len(loaded),
            "source_meta": source_meta,
        })

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    poly_path = Path(str(prefix) + "_predictive_poly.parquet")
    total_path = Path(str(prefix) + "_predictive_total.parquet")
    meta_path = Path(str(prefix) + "_meta.json")
    input_paths = {path.resolve() for _, poly, total in members
                   for path in (poly, total)}
    if any(path.resolve() in input_paths
           for path in (poly_path, total_path, meta_path)):
        raise ValueError("output prefix would overwrite an input forecast")
    # (keep, member, observation) -> rows.  Polygon and total use the same
    # member/index axes, preserving their paired simulator draw exactly.
    poly_array = np.stack(poly_out, axis=1).reshape(
        keep * len(loaded), poly_out[0].shape[1])
    total_array = np.stack(total_out, axis=1).reshape(
        keep * len(loaded), total_out[0].shape[1])
    pd.DataFrame({"tensor": poly_array.tolist()}).to_parquet(poly_path)
    pd.DataFrame({"tensor": total_array.tolist()}).to_parquet(total_path)
    metadata = {
        "method": "outcome-blind equal-weight deep ensemble of NPE forecasts",
        "weights_fixed_without_observed_outcomes": True,
        "exact_empirical_member_weights": True,
        "row_order": ("round-robin: output row r*K+m is selected draw r from "
                      "member m in command-line order"),
        "polygon_total_rows_paired": True,
        "layout_validation": (
            "matching source data_layout_sha256 where sibling metadata exists; "
            "otherwise dimensions only"),
        "n_members": len(loaded), "draws_per_member": int(keep),
        "total_output_draws": int(len(poly_array)), "members": records,
        "poly_output": str(poly_path), "poly_output_sha256": _hash(poly_path),
        "total_output": str(total_path), "total_output_sha256": _hash(total_path),
        "note": ("Forecast-level mixture reduces neural/amortisation variance; "
                 "it does not define a single parameter posterior or repair "
                 "scientific simulator misspecification."),
    }
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"wrote {poly_path}, {total_path}, and {meta_path}")


if __name__ == "__main__":
    main()
