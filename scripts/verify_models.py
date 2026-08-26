#!/usr/bin/env python3
"""Verify every model recipe and optionally replay the four core simulators.

This is a bounded execution audit, not a substitute for full-budget training.
It proves that every local recipe renders deterministically through the public
runner, every referenced implementation initializes, every historical result
has checksum-backed provenance, and (with ``--simulate-core``) the four core
simulators execute twice with bit-identical seeded outputs on retained data.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import COMPARISON_DIR  # noqa: E402
from oddrin_npe.core.data import (  # noqa: E402
    load_events_cached,
    load_multi_impacts_cached,
)
from oddrin_npe.core.model_registry import load_registry  # noqa: E402
from oddrin_npe.models import CORE_MODELS  # noqa: E402
from oddrin_npe.pipelines.runner import main as run_model  # noqa: E402
from scripts.check_entrypoints import _check, registered_targets  # noqa: E402


SEED = 31415
SIMULATION_SEED = 27182
CORE_REGISTRY_IDS = {
    "univariate_gaussian": "gaussian_npe",
    "univariate_student_t": "student_t_npe",
    "multivariate_gaussian": "multivariate_gaussian",
    "multivariate_student_t": "multivariate_student_t_245k",
}


def _target_tokens(model: dict) -> set[str]:
    targets = set()
    if implementation := model.get("implementation"):
        targets.add(implementation)
    for commands in model.get("commands", {}).values():
        for command in commands:
            targets.update(
                token
                for token in command
                if isinstance(token, str) and token.endswith((".py", ".sh", ".R"))
            )
    return targets


def _render_recipe(model_id: str) -> str:
    arguments = [
        model_id,
        "--stage", "all",
        "--device", "cpu",
        "--seed", str(SEED),
        "--dry-run",
    ]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        run_model(arguments)
    return output.getvalue()


def _portable_render(rendered: str) -> str:
    """Redact checkout/interpreter locations while retaining the exact recipe."""
    return rendered.replace(sys.executable, "{python}").replace(str(ROOT), "{project_root}")


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _core_smoke() -> dict[str, dict]:
    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    results = {}
    for model_id, definition in CORE_MODELS.items():
        prior = definition.build_prior()
        torch.manual_seed(SEED)
        theta_a = prior.sample(1)
        torch.manual_seed(SEED)
        theta_b = prior.sample(1)
        if not torch.equal(theta_a, theta_b):
            raise AssertionError(f"{model_id}: prior does not replay at a fixed seed")
        simulator = (
            definition.build_simulator(events, multi=multi, device="cpu")
            if definition.requires_multivariate_data
            else definition.build_simulator(events, device="cpu")
        )
        first = simulator.simulate(theta_a, subset="Test", seed=SIMULATION_SEED)
        second = simulator.simulate(theta_a, subset="Test", seed=SIMULATION_SEED)
        for key in ("total", "poly", "event_index"):
            if not torch.equal(first[key], second[key]):
                raise AssertionError(f"{model_id}: {key} does not replay exactly")
            if not torch.isfinite(first[key]).all():
                raise AssertionError(f"{model_id}: {key} contains a non-finite value")
        results[model_id] = {
            "status": "PASS",
            "registry_id": CORE_REGISTRY_IDS[model_id],
            "prior_sha256": _tensor_sha256(theta_a),
            "total_shape": list(first["total"].shape),
            "polygon_shape": list(first["poly"].shape),
            "event_index_shape": list(first["event_index"].shape),
            "total_sha256": _tensor_sha256(first["total"]),
            "polygon_sha256": _tensor_sha256(first["poly"]),
            "event_index_sha256": _tensor_sha256(first["event_index"]),
            "seed": SEED,
            "simulation_seed": SIMULATION_SEED,
            "device": "cpu",
        }
    return results


def verify(*, simulate_core: bool, timeout: float) -> tuple[list[dict], dict]:
    registry = load_registry()
    initialization = {}
    for target in registered_targets():
        ok, detail = _check(target, timeout)
        initialization[target.relative_to(ROOT).as_posix()] = {
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
        }

    core_results = _core_smoke() if simulate_core else {}
    core_by_registry = {
        result["registry_id"]: result for result in core_results.values()
    }
    rows = []
    recipe_outputs = {}
    for model in registry["models"]:
        model_id = model["id"]
        failures = []
        targets = sorted(_target_tokens(model))
        if model_id == "abc_smc":
            reproduction = model.get("reproduction", {})
            recipe_status = "PASS" if (
                reproduction.get("type") == "upstream-reference"
                and len(reproduction.get("commit", "")) == 40
                and reproduction.get("entrypoint", "").endswith(".R")
            ) else "FAIL"
            initialization_status = "UPSTREAM"
            if recipe_status != "PASS":
                failures.append("invalid upstream ABC-SMC reference")
        else:
            first_render = _render_recipe(model_id)
            second_render = _render_recipe(model_id)
            recipe_outputs[model_id] = _portable_render(first_render)
            expected_commands = len(model["commands"]["all"])
            command_lines = [
                line for line in first_render.splitlines()
                if line.startswith(("/", "bash ", "Rscript "))
            ]
            recipe_status = "PASS"
            if first_render != second_render:
                recipe_status = "FAIL"
                failures.append("dry-run rendering is not deterministic")
            if len(command_lines) != expected_commands:
                recipe_status = "FAIL"
                failures.append("rendered command count differs from registry")
            python_commands = [
                command for command in model["commands"]["all"]
                if len(command) >= 2 and str(command[1]).endswith(".py")
            ]
            seeded_commands = sum(
                "scripts/execute_reproducibly.py" in line for line in command_lines
            )
            if seeded_commands != len(python_commands):
                recipe_status = "FAIL"
                failures.append("not every Python command uses the seeded launcher")

            failed_targets = [
                target for target in targets
                if initialization.get(target, {}).get("status") != "PASS"
            ]
            initialization_status = "PASS" if not failed_targets else "FAIL"
            if failed_targets:
                failures.append(f"targets failed initialization: {', '.join(failed_targets)}")

        provenance_path = ROOT / "outputs" / "models" / model_id / "metadata" / "provenance.json"
        if provenance_path.is_file():
            provenance = json.loads(provenance_path.read_text())
            provenance_status = provenance["verification"]["status"]
            preserved_artifacts = provenance["preserved_artifacts"]["count"]
        else:
            provenance_status = "MISSING"
            preserved_artifacts = 0
        if provenance_status != "PASS":
            failures.append("checksum-backed provenance is unavailable or failed")

        core = core_by_registry.get(model_id)
        core_status = (
            core["status"] if core
            else ("NOT_RUN" if model_id in CORE_REGISTRY_IDS.values() else "N/A")
        )
        if simulate_core and model_id in CORE_REGISTRY_IDS.values() and core_status != "PASS":
            failures.append("core simulator replay failed")

        rows.append({
            "model_id": model_id,
            "scope": model["scope"],
            "family": model["family"],
            "recipe_render": recipe_status,
            "target_initialization": initialization_status,
            "provenance_status": provenance_status,
            "preserved_artifacts": preserved_artifacts,
            "core_seed_replay": core_status,
            "full_training_rerun": "not run; preserved outputs checksum-verified",
            "verification_status": "PASS" if not failures else "FAIL",
            "failures": " | ".join(failures),
        })

    summary = {
        "schema_version": 1,
        "models": len(rows),
        "passed": sum(row["verification_status"] == "PASS" for row in rows),
        "failed": sum(row["verification_status"] == "FAIL" for row in rows),
        "initialized_targets": len(initialization),
        "failed_targets": sum(item["status"] == "FAIL" for item in initialization.values()),
        "core_simulators_replayed": len(core_results),
        "seed": SEED,
        "simulation_seed": SIMULATION_SEED,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "limitation": (
            "This bounded audit does not repeat full-budget training. It combines exact "
            "recipe/initialization checks, core seeded execution, and checksum-backed "
            "historical outputs; full GPU reruns remain separately declared."
        ),
    }
    return rows, {
        "summary": summary,
        "models": rows,
        "initialization": initialization,
        "core_smoke": core_results,
        "recipe_dry_runs": recipe_outputs,
    }


def _write(rows: list[dict], report: dict, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-core", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="write .csv/.json audit files at this prefix",
    )
    args = parser.parse_args(argv)
    rows, report = verify(simulate_core=args.simulate_core, timeout=args.timeout)
    if args.output_prefix:
        _write(rows, report, args.output_prefix)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    if report["summary"]["failed"]:
        failed = ", ".join(row["model_id"] for row in rows if row["verification_status"] == "FAIL")
        raise SystemExit(f"model execution verification failed: {failed}")


if __name__ == "__main__":
    main()
