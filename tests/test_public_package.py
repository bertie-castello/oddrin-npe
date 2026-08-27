"""Public-package and compatibility invariants for the standalone repository."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from oddrin_npe.core.config import PROJECT_ROOT
from oddrin_npe.core.model_registry import load_registry
from oddrin_npe.models import (CORE_MODELS, MODEL_MODIFICATIONS, get_core_model,
                               get_model)
from oddrin_npe.benchmarks.core_models import (
    BOTTLENECK_RUNS,
    CONFIRMATORY_RUNS,
    DEFAULT_RUNS,
    IMPACT_TAIL_RUNS,
)
from oddrin_npe.pipelines.runner import (
    _seed_python_command,
    _source_hashes,
    main as run_model,
)
from oddrin_npe.simulation.mortality import MortalitySimulator
from scripts.releases.build_assets import (
    AssetPlan,
    SourceFile,
    _sha256 as release_sha256,
    _write_archive,
    build_plan,
)
from scripts.releases.fetch_assets import _download_release_asset, _safe_extract
from scripts.organize_outputs import _destination
from scripts.verify_banks import audit_bank


class PublicPackageTests(unittest.TestCase):
    def test_four_core_models_have_semantic_ids_and_matching_priors(self):
        self.assertEqual(
            set(CORE_MODELS),
            {
                "univariate_gaussian",
                "univariate_student_t",
                "multivariate_gaussian",
                "multivariate_student_t",
            },
        )
        for definition in CORE_MODELS.values():
            samples = definition.build_prior().sample(3)
            self.assertEqual(samples.shape, (3, len(definition.parameter_names)))

    def test_historical_model_alias_resolves_to_public_definition(self):
        self.assertIs(get_core_model("gaussian_npe"), CORE_MODELS["univariate_gaussian"])
        self.assertIs(
            get_core_model("multivariate_student_t_245k"),
            CORE_MODELS["multivariate_student_t"],
        )

    def test_seed_zero_core_benchmark_has_both_encoders_and_large_t_bank(self):
        multivariate = [run for run in DEFAULT_RUNS
                        if run.model_id.startswith("multivariate")]
        self.assertEqual(
            {run.encoder for run in multivariate},
            {"pooled_across_impacts", "per_impact"},
        )
        large_t = [run for run in multivariate
                   if run.model_id == "multivariate_student_t"
                   and run.bank_size > 500_000]
        self.assertEqual(len(large_t), 1)
        self.assertEqual(large_t[0].encoder, "pooled_across_impacts")
        large_gaussian = [
            run for run in multivariate
            if run.model_id == "multivariate_gaussian"
            and run.bank_size > 500_000
        ]
        self.assertEqual(len(large_gaussian), 1)
        self.assertEqual(large_gaussian[0].encoder, "pooled_across_impacts")

    def test_confirmatory_profile_is_the_exact_four_model_matrix(self):
        self.assertEqual(len(CONFIRMATORY_RUNS), 4)
        self.assertEqual(
            {(run.model_id, run.encoder, run.bank_size)
             for run in CONFIRMATORY_RUNS},
            {
                ("univariate_gaussian", "hierarchical_mortality", 61_440),
                ("univariate_student_t", "hierarchical_mortality", 61_440),
                ("multivariate_gaussian", "pooled_across_impacts", 245_760),
                ("multivariate_student_t", "pooled_across_impacts", 524_288),
            },
        )

    def test_bottleneck_profile_changes_only_context_width(self):
        self.assertEqual(
            [run.context_dim for run in BOTTLENECK_RUNS], [32, 64, 96, 128]
        )
        self.assertEqual(
            {(run.model_id, run.encoder, run.bank_size) for run in BOTTLENECK_RUNS},
            {("multivariate_gaussian", "pooled_across_impacts", 245_760)},
        )
        self.assertEqual(len({run.run_stub for run in BOTTLENECK_RUNS}), 4)

    def test_impact_specific_tail_profile_is_isolated_from_core_models(self):
        from scripts.build_bank import VARIANTS

        model_id = "multivariate_student_t_impact_tails"
        self.assertNotIn(model_id, CORE_MODELS)
        self.assertIn(model_id, MODEL_MODIFICATIONS)
        definition = get_model(model_id)
        self.assertEqual(len(definition.parameter_names), 22)
        draws = definition.build_prior().sample(8)
        self.assertEqual(draws.shape, (8, 22))
        self.assertTrue(definition.build_prior().within_support(draws).all())
        self.assertEqual(
            [(run.model_id, run.encoder, run.bank_size)
             for run in IMPACT_TAIL_RUNS],
            [(model_id, "pooled_across_impacts", 245_760)],
        )
        self.assertEqual(
            VARIANTS["multi_t_impact_tails"][2:],
            ("simbank_multi_t_impact_tails", 25_000),
        )

    def test_legacy_import_resolves_to_canonical_simulator(self):
        from npe_oddrin.simulator import MortalitySimulator as LegacySimulator

        self.assertIs(LegacySimulator, MortalitySimulator)

    def test_legacy_wrappers_preserve_referenced_private_helpers(self):
        from npe_oddrin.gbi import _seg_sum as legacy_seg_sum
        from npe_oddrin.npe import _device as legacy_device
        from npe_oddrin.rnpe import _determined_by as legacy_determined_by
        from oddrin_npe.strategies.gbi import _seg_sum
        from oddrin_npe.strategies.npe import _device
        from oddrin_npe.strategies.rnpe import _determined_by

        self.assertIs(legacy_seg_sum, _seg_sum)
        self.assertIs(legacy_device, _device)
        self.assertIs(legacy_determined_by, _determined_by)

    def test_public_script_tree_contains_no_phase_entry_points(self):
        scripts = PROJECT_ROOT / "scripts"
        self.assertFalse(list(scripts.glob("phase*")))
        self.assertGreater(len(list((PROJECT_ROOT / "legacy").glob("phase*.py"))), 100)

    def test_model_view_collision_names_are_unique_and_stable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            view = root / "views"
            view.mkdir()
            destinations = []
            for branch in ("local", "cuda", "archive"):
                source = root / branch / "run" / "result.pt"
                source.parent.mkdir(parents=True)
                source.write_bytes(branch.encode())
                destination = _destination(view, source)
                destination.symlink_to(os.path.relpath(source, destination.parent))
                destinations.append(destination)
            self.assertEqual(len(set(destinations)), 3)
            self.assertEqual(
                [_destination(view, root / branch / "run" / "result.pt") for branch in (
                    "local", "cuda", "archive")
                ],
                destinations,
            )

    def test_all_four_core_models_have_reproduction_commands(self):
        models = load_registry()["by_id"]
        registry_ids = (
            "gaussian_npe",
            "student_t_npe",
            "multivariate_gaussian",
            "multivariate_student_t_245k",
        )
        for model_id in registry_ids:
            self.assertIn("all", models[model_id]["commands"])
            for command in models[model_id]["commands"]["all"]:
                target = next(
                    (PROJECT_ROOT / token for token in command if token.endswith((".py", ".sh"))),
                    None,
                )
                self.assertIsNotNone(target)
                self.assertTrue(target.is_file(), target)

    def test_every_registry_row_has_a_complete_reproduction_contract(self):
        models = load_registry()["models"]
        for model in models:
            if model["id"] == "abc_smc":
                upstream = model.get("reproduction", {})
                self.assertEqual(upstream.get("type"), "upstream-reference")
                self.assertTrue(upstream.get("repository"))
                self.assertEqual(len(upstream.get("commit", "")), 40)
                self.assertTrue(upstream.get("entrypoint", "").endswith(".R"))
                continue
            self.assertIn("all", model.get("commands", {}), model["id"])
            for command in model["commands"]["all"]:
                targets = [
                    PROJECT_ROOT / token
                    for token in command
                    if token.endswith((".py", ".sh", ".R"))
                ]
                self.assertTrue(targets, model["id"])
                self.assertTrue(all(target.is_file() for target in targets), targets)

    def test_reproducible_launcher_controls_all_process_rngs(self):
        source = """
import random
import numpy as np
import torch
print(random.random(), np.random.random(), torch.rand(1).item(), hash('variant'))
"""
        with tempfile.TemporaryDirectory() as temporary:
            probe = Path(temporary) / "probe.py"
            probe.write_text(source)

            def run(seed: int) -> str:
                environment = os.environ.copy()
                environment["PYTHONHASHSEED"] = str(seed)
                return subprocess.check_output(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "execute_reproducibly.py"),
                        "--seed",
                        str(seed),
                        "--",
                        str(probe),
                    ],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    text=True,
                ).strip()

            self.assertEqual(run(7301), run(7301))
            self.assertNotEqual(run(7301), run(7302))

    def test_runner_wraps_and_hashes_python_entry_points(self):
        command = [sys.executable, "legacy/phase2_train.py", "--help"]
        wrapped = _seed_python_command(command, 811)
        self.assertEqual(
            wrapped[1:5],
            ["scripts/execute_reproducibly.py", "--seed", "811", "--"],
        )
        hashes = _source_hashes([wrapped], "legacy/phase2_train.py")
        self.assertEqual(
            set(hashes),
            {"scripts/execute_reproducibly.py", "legacy/phase2_train.py"},
        )
        self.assertTrue(all(len(digest) == 64 for digest in hashes.values()))

    def test_runner_dry_run_is_timestamp_free_and_repeatable(self):
        arguments = [
            "active_r_threshold", "--stage", "all", "--device", "cpu",
            "--seed", "811", "--dry-run",
        ]
        outputs = []
        for _ in range(2):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                run_model(arguments)
            outputs.append(stream.getvalue())
        self.assertEqual(outputs[0], outputs[1])
        self.assertIn("all-seed811-dry-run", outputs[0])

    def test_structural_variant_bank_seeds_are_fixed(self):
        from scripts.build_bank import VARIANTS

        legacy_path = str(PROJECT_ROOT / "legacy")
        sys.path.insert(0, legacy_path)
        try:
            from legacy.phase2_structural import VARIANT_BANK_SEEDS
        finally:
            sys.path.remove(legacy_path)
        expected = {"magx": 13100, "robit": 13200, "pool": 13300}
        self.assertEqual(VARIANT_BANK_SEEDS, expected)
        self.assertEqual(
            {name: VARIANTS[name][3] for name in expected},
            expected,
        )

    def test_install_requirements_match_package_metadata(self):
        project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
        package_requirements = set(project["project"]["dependencies"])
        file_requirements = {
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        # Strip the sole explanatory inline comment before comparing.
        file_requirements = {line.split("#", 1)[0].rstrip() for line in file_requirements}
        self.assertEqual(package_requirements, file_requirements)
        self.assertFalse(any(requirement.startswith("sbi") for requirement in package_requirements))

    def test_release_planner_fails_closed_on_broken_bank_link(self):
        spec = {
            "archive_format": "tar.gz",
            "directory_assets": [
                {
                    "group": "simulation_banks",
                    "glob": "artifacts/simbank*",
                    "asset_prefix": "simulation-bank",
                }
            ],
            "file_assets": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bank = root / "artifacts" / "simbank"
            bank.mkdir(parents=True)
            (bank / "chunk.pt").write_bytes(b"bank")
            (root / "artifacts" / "simbank_missing").symlink_to(root / "not-present")
            plans, missing = build_plan(spec, root)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].group, "simulation_banks")
        self.assertEqual(len(missing), 1)
        self.assertIn("simbank_missing", missing[0])

    def test_release_planner_chunks_large_banks_below_asset_limit(self):
        spec = {
            "archive_format": "tar.gz",
            "directory_assets": [
                {
                    "group": "simulation_banks",
                    "glob": "artifacts/simbank*",
                    "asset_prefix": "simulation-bank",
                    "max_uncompressed_bytes": 8,
                }
            ],
            "file_assets": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bank = root / "artifacts" / "simbank_multi"
            bank.mkdir(parents=True)
            for index in range(4):
                (bank / f"chunk_{index:04d}.pt").write_bytes(b"bank")
            plans, missing = build_plan(spec, root)

        self.assertFalse(missing)
        self.assertEqual(
            [plan.name for plan in plans],
            [
                "simulation-bank-multi-part01.tar.gz",
                "simulation-bank-multi-part02.tar.gz",
            ],
        )
        self.assertTrue(all(plan.size <= 8 for plan in plans))
        self.assertEqual(sum(len(plan.files) for plan in plans), 4)

    def test_simulation_bank_audit_detects_layout_and_schema_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            bank = Path(temporary) / "simbank_fixture"
            bank.mkdir()
            for index in range(2):
                torch_payload = {
                    "theta": torch.zeros(3, 12),
                    "total": torch.zeros(3, 57),
                    "poly": torch.zeros(3, 649),
                }
                torch.save(torch_payload, bank / f"chunk_{index:04d}.pt")
            valid = audit_bank(bank, None, full_hash=False)
            self.assertEqual(valid["status"], "PASS")
            self.assertEqual(valid["chunks"], 2)
            self.assertEqual(valid["rows"], 6)

            (bank / "chunk_0001.pt").rename(bank / "chunk_0002.pt")
            corrupt = audit_bank(bank, None, full_hash=False)
            self.assertEqual(corrupt["status"], "FAIL")
            self.assertIn("contiguous", corrupt["failures"])

    def test_release_archive_is_deterministic_and_round_trips(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            first = source / "a.bin"
            second = source / "nested" / "z.json"
            second.parent.mkdir()
            first.write_bytes(b"\x00simulation-bank\xff")
            second.write_text('{"metric": 1.25}\n')
            plan = AssetPlan(
                "test",
                "fixture.tar.gz",
                (
                    SourceFile(first, "artifacts/a.bin", first.stat().st_size),
                    SourceFile(second, "outputs/z.json", second.stat().st_size),
                ),
            )
            archive_one = root / "one.tar.gz"
            archive_two = root / "two.tar.gz"
            _write_archive(plan, archive_one)
            _write_archive(plan, archive_two)
            self.assertEqual(release_sha256(archive_one), release_sha256(archive_two))

            destination = root / "restored"
            _safe_extract(archive_one, destination)
            self.assertEqual((destination / "artifacts" / "a.bin").read_bytes(), first.read_bytes())
            self.assertEqual((destination / "outputs" / "z.json").read_bytes(), second.read_bytes())

    def test_release_downloader_uses_authenticated_cli_atomically(self):
        payload = b"private-release-asset"

        def fake_run(command, *, check):
            self.assertTrue(check)
            self.assertEqual(command[:3], ["gh", "release", "download"])
            download_dir = Path(command[command.index("--dir") + 1])
            asset_name = command[command.index("--pattern") + 1]
            (download_dir / asset_name).write_bytes(payload)
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "cache" / "asset.tar.gz"
            with (
                patch("scripts.releases.fetch_assets.shutil.which", return_value="/usr/bin/gh"),
                patch("scripts.releases.fetch_assets.subprocess.run", side_effect=fake_run),
            ):
                _download_release_asset(
                    "owner/private-repository", "artifacts-v0.2.0",
                    "asset.tar.gz", destination,
                )
            self.assertEqual(destination.read_bytes(), payload)
            self.assertFalse(destination.with_suffix(".gz.partial").exists())

    def test_release_extractor_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "unsafe.tar.gz"
            payload = b"must-not-escape"
            with tarfile.open(archive_path, "w:gz") as archive:
                info = tarfile.TarInfo("../escaped.txt")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            with self.assertRaisesRegex(ValueError, "unsafe archive member"):
                _safe_extract(archive_path, root / "destination")
            self.assertFalse((root / "escaped.txt").exists())


if __name__ == "__main__":
    unittest.main()
