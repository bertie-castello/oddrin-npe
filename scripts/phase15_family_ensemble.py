"""Build a fixed equal-family predictive mixture without reading outcomes.

Each ``--member`` is ``FAMILY/LABEL=POLY_PARQUET,TOTAL_PARQUET``.  Families
receive exactly equal empirical weight; members within a family receive counts
that differ by at most one draw.  This is useful when one scientific family
has several independently trained seeds: adding seeds must not silently give
that family more model weight.

The output rows alternate families and the same source-row index is used for
the polygon and total files.  By default, each input pair must also use the
project's common model-prefix naming convention; this prevents a separately
rebuilt total forecast from being silently described as paired with a polygon
forecast.  No observed outcome value or score field is referenced when fixing
weights or choosing rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_forecast_ensemble import (  # noqa: E402
    _hash, _indices, _load, _source_metadata,
)


def _parse_member(value: str):
    if "=" not in value:
        raise ValueError(
            "--member must be FAMILY/LABEL=POLY_PARQUET,TOTAL_PARQUET")
    identity, files = value.split("=", 1)
    if "/" not in identity:
        raise ValueError("member identity must contain FAMILY/LABEL")
    family, label = (item.strip() for item in identity.split("/", 1))
    paths = [Path(item.strip()).expanduser() for item in files.split(",")]
    if not family or not label or len(paths) != 2:
        raise ValueError(
            "--member must be FAMILY/LABEL=POLY_PARQUET,TOTAL_PARQUET")
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(f"missing forecast for {family}/{label}")
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("polygon and total paths must differ")
    return family, label, paths[0], paths[1]


def _allocate(total: int, n_members: int) -> list[int]:
    if total < n_members:
        raise ValueError("family draw target is smaller than its member count")
    base, remainder = divmod(total, n_members)
    return [base + int(index < remainder) for index in range(n_members)]


def _common_model_prefix(poly_path: Path, total_path: Path) -> str | None:
    """Return the shared predictive prefix, or ``None`` if it is unverified.

    Phase predictive polygon and total files written by one simulator call use
    ``PREFIX_predictive_{poly,total}.parquet``.  Equal row counts alone cannot
    establish pairing: in particular, independently rebuilt totals can have
    the same number of rows while using different simulator noise.
    """
    poly_suffix = "_predictive_poly.parquet"
    total_suffix = "_predictive_total.parquet"
    poly_name, total_name = str(poly_path), str(total_path)
    if not poly_name.endswith(poly_suffix) or not total_name.endswith(total_suffix):
        return None
    poly_prefix = Path(poly_name[:-len(poly_suffix)]).resolve()
    total_prefix = Path(total_name[:-len(total_suffix)]).resolve()
    return str(poly_prefix) if poly_prefix == total_prefix else None


def _source_pairing_metadata(poly_path: Path, total_path: Path,
                             poly_sha: str, total_sha: str,
                             poly_shape: tuple[int, int],
                             total_shape: tuple[int, int],
                             common_prefix: str | None) -> tuple[dict | None, str]:
    """Read only pairing/provenance fields from an optional sibling metadata.

    ``_source_metadata`` performs the existing hash checks.  Newer artifacts
    additionally record both hashes, shapes, and an explicit statement that
    the arrays came from one simulator call.  Older Phase-7 artifacts predate
    that schema, so their common-prefix convention is retained but labelled as
    legacy rather than hash-locked provenance.
    """
    if common_prefix is None:
        return None, "unverified_separate_marginals_only"
    source_meta = _source_metadata(
        poly_path, total_path, poly_sha, total_sha)
    if source_meta is None:
        return None, "legacy_common_model_prefix"

    raw_meta = json.loads(Path(source_meta["path"]).read_text())
    recorded_poly = raw_meta.get("predictive_poly", {})
    recorded_total = raw_meta.get("predictive_total", {})
    shapes_match = (
        recorded_poly.get("shape") in (None, list(poly_shape))
        and recorded_total.get("shape") in (None, list(total_shape)))
    if not shapes_match:
        raise ValueError(
            f"source metadata predictive shape mismatch for {poly_path}")
    hashes_locked = (
        recorded_poly.get("sha256") == poly_sha
        and recorded_total.get("sha256") == total_sha)
    joint_statement = raw_meta.get("predictive_row_alignment")
    source_meta.update({
        "artifact_hashes_recorded_and_matched": hashes_locked,
        "predictive_shapes_recorded_and_matched": (
            recorded_poly.get("shape") == list(poly_shape)
            and recorded_total.get("shape") == list(total_shape)),
        "predictive_row_alignment": joint_statement,
        "model_name": raw_meta.get("name"),
        "legacy_seed": raw_meta.get("seed"),
        "rho": raw_meta.get("rho"),
        "variant": raw_meta.get("variant"),
    })
    status = ("hash_locked_joint_generation_metadata"
              if hashes_locked and joint_statement
              else "legacy_common_model_prefix")
    return source_meta, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", action="append", default=[])
    parser.add_argument("--draws-per-family", type=int, default=None)
    parser.add_argument(
        "--allow-unverified-input-pairing", action="store_true",
        help=("allow polygon/total inputs without a common model prefix; "
              "the output metadata will explicitly mark rows as unpaired and "
              "the result is suitable only for separate marginal scoring"))
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    raw = [_parse_member(value) for value in args.member]
    if len(raw) < 2:
        raise SystemExit("provide at least two members")
    identities = [(family, label) for family, label, _, _ in raw]
    if len(set(identities)) != len(identities):
        raise ValueError("family/member identities must be unique")
    paths = [path.resolve() for _, _, poly, total in raw
             for path in (poly, total)]
    if len(set(paths)) != len(paths):
        raise ValueError("an input forecast path was reused")

    loaded = []
    for family, label, poly_path, total_path in raw:
        poly, total = _load(poly_path), _load(total_path)
        if len(poly) != len(total):
            raise ValueError(f"draw-count mismatch for {family}/{label}")
        poly_sha, total_sha = _hash(poly_path), _hash(total_path)
        common_prefix = _common_model_prefix(poly_path, total_path)
        if common_prefix is None and not args.allow_unverified_input_pairing:
            raise ValueError(
                f"unverified polygon/total pairing for {family}/{label}: "
                "inputs must share PREFIX_predictive_poly.parquet and "
                "PREFIX_predictive_total.parquet; use "
                "--allow-unverified-input-pairing only for separate marginal "
                "scoring")
        source_meta, pairing_status = _source_pairing_metadata(
            poly_path, total_path, poly_sha, total_sha,
            tuple(poly.shape), tuple(total.shape), common_prefix)
        loaded.append({
            "family": family, "label": label,
            "poly_path": poly_path, "total_path": total_path,
            "poly": poly, "total": total,
            "poly_sha256": poly_sha, "total_sha256": total_sha,
            "common_model_prefix": common_prefix,
            "pairing_status": pairing_status,
            "source_meta": source_meta,
        })
    if len({row["poly"].shape[1] for row in loaded}) != 1:
        raise ValueError("polygon dimensions differ")
    if len({row["total"].shape[1] for row in loaded}) != 1:
        raise ValueError("total dimensions differ")
    if len({row["poly_sha256"] for row in loaded}) != len(loaded) \
            or len({row["total_sha256"] for row in loaded}) != len(loaded):
        raise ValueError("duplicate forecast content would double model weight")

    family_names = []
    for row in loaded:
        if row["family"] not in family_names:
            family_names.append(row["family"])
    if len(family_names) < 2:
        raise ValueError("equal-family mixture requires at least two families")
    by_family = {
        family: [row for row in loaded if row["family"] == family]
        for family in family_names
    }
    default_draws = min(sum(len(row["poly"]) for row in rows)
                        for rows in by_family.values())
    n_family = default_draws if args.draws_per_family is None \
        else int(args.draws_per_family)
    if n_family < 2:
        raise ValueError("--draws-per-family must be at least two")

    family_poly, family_total, records = [], [], []
    for family in family_names:
        rows = by_family[family]
        counts = _allocate(n_family, len(rows))
        poly_parts, total_parts = [], []
        for row, count in zip(rows, counts):
            if count > len(row["poly"]):
                raise ValueError(
                    f"{family}/{row['label']} has fewer than {count} draws")
            index = _indices(len(row["poly"]), count)
            poly_parts.append(row["poly"][index])
            total_parts.append(row["total"][index])
            records.append({
                "family": family, "label": row["label"],
                "poly_path": str(row["poly_path"]),
                "poly_sha256": row["poly_sha256"],
                "total_path": str(row["total_path"]),
                "total_sha256": row["total_sha256"],
                "available_draws": int(len(row["poly"])),
                "used_draws": int(count),
                "empirical_weight": count / (n_family * len(family_names)),
                "subsample_index_sha256": hashlib.sha256(
                    index.astype(np.int64).tobytes()).hexdigest(),
                "input_polygon_total_pairing": (
                    row["pairing_status"]),
                "common_model_prefix": row["common_model_prefix"],
                "source_meta": row["source_meta"],
            })
        family_poly.append(np.concatenate(poly_parts))
        family_total.append(np.concatenate(total_parts))

    # (draw-within-family, family, observation) gives exact equal family
    # weight in every complete block of F output rows.
    poly_out = np.stack(family_poly, axis=1).reshape(
        n_family * len(family_names), family_poly[0].shape[1])
    total_out = np.stack(family_total, axis=1).reshape(
        n_family * len(family_names), family_total[0].shape[1])
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    poly_path = Path(str(prefix) + "_predictive_poly.parquet")
    total_path = Path(str(prefix) + "_predictive_total.parquet")
    meta_path = Path(str(prefix) + "_meta.json")
    if any(path.resolve() in set(paths)
           for path in (poly_path, total_path, meta_path)):
        raise ValueError("output would overwrite an input")
    pd.DataFrame({"tensor": poly_out.tolist()}).to_parquet(poly_path)
    pd.DataFrame({"tensor": total_out.tolist()}).to_parquet(total_path)
    all_inputs_pair_declared = all(
        row["pairing_status"] != "unverified_separate_marginals_only"
        for row in loaded)
    meta = {
        "method": "outcome-blind equal-family predictive mixture",
        "weights_fixed_without_observed_outcomes": True,
        "observed_outcome_values_referenced": False,
        "observed_score_fields_referenced_for_weights_or_rows": False,
        "family_weights": {
            family: 1.0 / len(family_names) for family in family_names},
        "exact_empirical_family_weights": True,
        "within_family_policy": (
            "equal member counts up to the unavoidable one-draw remainder"),
        "row_order": "round-robin families for each within-family draw",
        "same_polygon_total_source_indices_applied": True,
        "all_input_pairs_declared_by_common_model_prefix": (
            all_inputs_pair_declared),
        "polygon_total_rows_paired": all_inputs_pair_declared,
        "pairing_note": (
            "A common source-row index preserves input pairing but cannot "
            "create pairing for independently generated polygon and total "
            "files. Unverified inputs are allowed only by explicit override "
            "and make this a marginal-only mixture."),
        "draws_per_family": n_family,
        "total_draws": int(len(poly_out)),
        "members": records,
        "poly_output": str(poly_path),
        "poly_output_sha256": _hash(poly_path),
        "total_output": str(total_path),
        "total_output_sha256": _hash(total_path),
        "scientific_note": (
            "This averages scientific families and training seeds; it does "
            "not create a single parameter posterior. The repeatedly used "
            "real test split remains exploratory only."),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {poly_path}, {total_path}, and {meta_path}")


if __name__ == "__main__":
    main()
