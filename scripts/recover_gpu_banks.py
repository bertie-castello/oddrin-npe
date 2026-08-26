#!/usr/bin/env python3
"""Safely restore offloaded simulation banks from an SSH-accessible GPU host."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import CACHE_DIR  # noqa: E402
from scripts.verify_banks import audit, audit_bank, expected_manifests  # noqa: E402


OFFLOADED_BANKS = (
    "simbank_multi",
    "simbank_multi_t",
    "simbank_phase30_joint_hazardshare_t",
    "simbank_phase30_joint_nugget_t",
    "simbank_phase30_joint_range_t",
)


def _remote_root(argument: str | None, banks: list[str]) -> str:
    if argument:
        return argument.rstrip("/")
    parents = set()
    for name in banks:
        target = CACHE_DIR / name
        if target.is_symlink():
            parents.add(str(Path(os.readlink(target)).parent))
    if len(parents) == 1:
        return parents.pop().rstrip("/")
    raise SystemExit(
        "set --remote-root or NPE_REMOTE_OFFLOAD; it could not be inferred "
        "from the preserved links"
    )


def _rsync_command(
    *, host: str, port: int, user: str, remote_root: str, name: str, staging: Path
) -> list[str]:
    remote_path = shlex.quote(f"{remote_root}/{name}")
    return [
        "rsync",
        "-rlpt",
        "--partial",
        "--info=progress2",
        "--no-o",
        "--no-g",
        "-e",
        f"ssh -p {port}",
        f"{user}@{host}:{remote_path}/",
        f"{staging}/",
    ]


def _install_verified_bank(staging: Path, target: Path) -> None:
    if target.exists() or (target.is_symlink() and target.exists()):
        raise RuntimeError(f"refusing to replace existing bank: {target}")
    if target.is_symlink():
        backup = target.with_name(f".offloaded-{target.name}.link")
        if backup.exists() or backup.is_symlink():
            raise RuntimeError(f"temporary link backup already exists: {backup}")
        target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            backup.rename(target)
            raise
        backup.unlink()
    else:
        staging.rename(target)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("POD_IP"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POD_PORT", "22")))
    parser.add_argument("--user", default=os.environ.get("POD_USER", "root"))
    parser.add_argument(
        "--remote-root",
        default=os.environ.get("NPE_REMOTE_OFFLOAD"),
        help="remote parent directory; otherwise infer it from preserved broken links",
    )
    parser.add_argument(
        "--bank",
        action="append",
        choices=OFFLOADED_BANKS,
        help="restore one bank (repeatable); default: all known offloaded banks",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="copy, fully validate, and install banks; without this flag only print the plan",
    )
    args = parser.parse_args(argv)
    if not args.host:
        raise SystemExit("set POD_IP or pass --host")
    banks = list(dict.fromkeys(args.bank or OFFLOADED_BANKS))
    remote_root = _remote_root(args.remote_root, banks)
    manifests = expected_manifests()

    for executable in ("ssh", "rsync"):
        if args.apply and not shutil.which(executable):
            raise SystemExit(f"required executable not found: {executable}")

    plans = []
    for name in banks:
        target = CACHE_DIR / name
        staging = CACHE_DIR / f".recovering-{name}"
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing bank: {target}")
        if not target.is_symlink():
            raise SystemExit(f"expected a preserved broken link at {target}")
        if staging.exists() or staging.is_symlink():
            raise SystemExit(
                f"staging path already exists: {staging}; inspect it before retrying"
            )
        command = _rsync_command(
            host=args.host,
            port=args.port,
            user=args.user,
            remote_root=remote_root,
            name=name,
            staging=staging,
        )
        plans.append((name, target, staging, command))
        print(" ".join(shlex.quote(token) for token in command))

    if not args.apply:
        print("dry run only; pass --apply after confirming the five remote paths")
        return

    for name, target, staging, command in plans:
        staging.mkdir(parents=False)
        print(f"copying {name}", flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(
                f"rsync failed for {name}; partial data was retained at {staging}"
            ) from exc
        result = audit_bank(staging, manifests.get(name), full_hash=True)
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["status"] != "PASS":
            raise SystemExit(
                f"verification failed for {name}; original link was preserved and "
                f"copied data remains at {staging}"
            )
        _install_verified_bank(staging, target)
        print(f"installed verified bank at {target.relative_to(ROOT)}")

    _, summary = audit(full_hash=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failed"] or summary["missing"]:
        raise SystemExit("recovery finished but the complete bank audit is not yet clean")


if __name__ == "__main__":
    main()
