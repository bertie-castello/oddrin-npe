"""Consistent local/CUDA launcher for registered model iterations.

Examples
--------
``oddrin-npe run --list``
``oddrin-npe run univariate_student_t --device cpu --stage all``
``oddrin-npe run multivariate_gaussian --device cuda --stage bank``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from oddrin_npe import __version__

from oddrin_npe.core.model_registry import (  # noqa: E402
    get_model,
    load_registry,
    model_output_dir,
)
from oddrin_npe.core.config import (  # noqa: E402
    ABCSMC_FILE,
    ARTIFACT_DIR,
    CACHE_DIR,
    DATA_DIR,
    LEGACY_OUTPUT_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
)

ROOT = PROJECT_ROOT

PUBLIC_MODEL_ALIASES = {
    "univariate_gaussian": "gaussian_npe",
    "univariate_student_t": "student_t_npe",
    "multivariate_student_t": "multivariate_student_t_245k",
}


def _device(requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, requested
    import torch

    if torch.cuda.is_available():
        return "cuda", "cuda"
    train = "mps" if torch.backends.mps.is_available() else "cpu"
    return "cpu", train


def _format_command(command: list[str], values: dict[str, object]) -> list[str]:
    return [part.format(**values) for part in command]


def _seed_python_command(command: list[str], seed: int) -> list[str]:
    """Route Python scripts through the shared reproducibility boundary."""
    if len(command) >= 2 and command[1].endswith(".py"):
        return [
            command[0],
            "scripts/execute_reproducibly.py",
            "--seed",
            str(seed),
            "--",
            *command[1:],
        ]
    return command


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _source_hashes(commands: list[list[str]], implementation: str | None) -> dict[str, str]:
    """Hash repository entry points used by a rendered run contract."""
    candidates = {
        token
        for command in commands
        for token in command
        if token.endswith((".py", ".sh", ".R"))
    }
    if implementation:
        candidates.add(implementation)
    hashes = {}
    for candidate in sorted(candidates):
        path = Path(candidate)
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        if path.is_file() and path.is_relative_to(ROOT.resolve()):
            hashes[path.relative_to(ROOT.resolve()).as_posix()] = _sha256(path)
    return hashes


def _git_commit() -> str | None:
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return process.stdout.strip() if process.returncode == 0 else None


def _write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _print_models() -> None:
    models = load_registry()["models"]
    widths = (
        max(len(model["id"]) for model in models),
        max(len(model["scope"]) for model in models),
        max(len(model["status"]) for model in models),
    )
    for model in models:
        runnable = ",".join(sorted(model.get("commands", {}))) or "metrics-only"
        print(
            f"{model['id']:<{widths[0]}}  {model['scope']:<{widths[1]}}  "
            f"{model['status']:<{widths[2]}}  {runnable:<18}  {model['label']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="stable id from configs/models.json")
    parser.add_argument("--list", action="store_true", help="list all registered models")
    parser.add_argument("--stage", default="all", help="registered stage (default: all)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--python", default=sys.executable, help="Python executable")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--run-id", default=None, help="stable run directory name")
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args(argv)

    if args.list or args.model is None:
        _print_models()
        return

    requested_model = args.model
    registry_id = PUBLIC_MODEL_ALIASES.get(requested_model, requested_model)
    model = get_model(registry_id)
    commands = model.get("commands", {}).get(args.stage)
    if not commands:
        available = ", ".join(sorted(model.get("commands", {}))) or "none"
        raise SystemExit(
            f"{requested_model!r} has no {args.stage!r} runner; registered stages: "
            f"{available}. "
            "Its preserved artifacts remain available through the output catalog."
        )

    sim_device, train_device = _device(args.device)
    budget = args.budget or int(model.get("simulation_budget") or 61440)
    if args.run_id:
        run_id = args.run_id
    elif args.dry_run:
        run_id = f"{args.stage}-seed{args.seed}-dry-run"
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{args.stage}-seed{args.seed}-{stamp}"
    run_dir = model_output_dir(registry_id) / "runs" / run_id
    artifact_root = run_dir / "artifacts"
    values = {
        "python": str(Path(args.python).expanduser()),
        "budget": budget,
        "seed": args.seed,
        "sim_device": sim_device,
        "train_device": train_device,
        "project_root": str(PROJECT_ROOT),
        "data_dir": str(DATA_DIR),
        "cache_dir": str(CACHE_DIR),
        "legacy_output_dir": str(LEGACY_OUTPUT_DIR),
        "output_dir": str(artifact_root),
    }
    rendered = [
        _seed_python_command(_format_command(command, values), args.seed)
        for command in commands
    ]
    extra = list(extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if extra:
        rendered[-1].extend(extra)

    if args.dry_run:
        print(
            f"model={requested_model} registry_id={registry_id} "
            f"sim_device={sim_device} train_device={train_device}"
        )
        for command in rendered:
            print(shlex.join(command))
        return

    if run_dir.exists() and not args.run_id:
        raise SystemExit(f"generated run directory already exists: {run_dir}")
    run_root = artifact_root if model.get("isolated_output", True) else LEGACY_OUTPUT_DIR
    log_root = run_dir / "logs"
    run_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = log_root / "pipeline.log"
    manifest_path = run_dir / "run.json"

    env = os.environ.copy()
    env.update({
        "ODDRIN_PROJECT_ROOT": str(PROJECT_ROOT),
        "ODDRIN_DATA_DIR": str(DATA_DIR),
        "ODDRIN_ARTIFACT_DIR": str(ARTIFACT_DIR),
        "ODDRIN_CACHE_DIR": str(CACHE_DIR),
        "ODDRIN_OUTPUT_DIR": str(run_root),
        "ODDRIN_REFERENCE_OUTPUT_DIR": str(LEGACY_OUTPUT_DIR),
        "ODDRIN_ABCSMC_FILE": str(ABCSMC_FILE),
        "ODDRIN_SIM_DEVICE": sim_device,
        "ODDRIN_TRAIN_DEVICE": train_device,
        "PY": values["python"],
        "PYTHONHASHSEED": str(args.seed),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONUNBUFFERED": "1",
    })

    registry_path = PROJECT_ROOT / "configs" / "models.json"
    dependency_files = (
        "pyproject.toml",
        "requirements.txt",
        "requirements-lock.txt",
        "requirements-gpu-cu128.txt",
    )
    manifest = {
        "schema_version": 1,
        "status": "running",
        "model": requested_model,
        "registry_id": registry_id,
        "canonical_id": model.get("canonical_id"),
        "stage": args.stage,
        "run_id": run_id,
        "seed": args.seed,
        "simulation_budget": budget,
        "simulation_device": sim_device,
        "training_device": train_device,
        "commands": rendered,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "registry_sha256": _sha256(registry_path),
        "source_sha256": _source_hashes(rendered, model.get("implementation")),
        "dependency_sha256": {
            relative: _sha256(ROOT / relative)
            for relative in dependency_files
            if (ROOT / relative).is_file()
        },
        "package_version": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                distribution: _installed_version(distribution)
                for distribution in (
                    "torch",
                    "numpy",
                    "pandas",
                    "pyarrow",
                    "scipy",
                    "scikit-learn",
                    "matplotlib",
                    "rdata",
                )
            },
            "determinism": {
                "PYTHONHASHSEED": env["PYTHONHASHSEED"],
                "CUBLAS_WORKSPACE_CONFIG": env["CUBLAS_WORKSPACE_CONFIG"],
                "torch_deterministic_algorithms": False,
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
            },
        },
        "artifact_directory": str(artifact_root.relative_to(PROJECT_ROOT)),
        "log": str(log_path.relative_to(PROJECT_ROOT)),
    }
    _write_manifest(manifest_path, manifest)

    try:
        with log_path.open("w", encoding="utf-8") as log:
            for command in rendered:
                heading = f"$ {shlex.join(command)}\n"
                print(heading, end="")
                log.write(heading)
                log.flush()
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="")
                    log.write(line)
                returncode = process.wait()
                if returncode:
                    raise RuntimeError(f"command failed with exit code {returncode}")
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = str(exc)
        _write_manifest(manifest_path, manifest)
        raise

    manifest["status"] = "completed"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["files"] = sum(1 for path in artifact_root.rglob("*") if path.is_file())
    _write_manifest(manifest_path, manifest)

    subprocess.run(
        [sys.executable, "scripts/organize_outputs.py", "--models", registry_id],
        cwd=ROOT,
        check=True,
    )
    print(f"completed {requested_model!r}; log: {log_path}")


if __name__ == "__main__":
    main()
