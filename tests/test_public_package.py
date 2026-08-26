"""Public-package and compatibility invariants for the standalone repository."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from oddrin_npe.core.config import PROJECT_ROOT
from oddrin_npe.core.model_registry import load_registry
from oddrin_npe.models import CORE_MODELS, get_core_model
from oddrin_npe.simulation.mortality import MortalitySimulator
from scripts.releases.build_assets import build_plan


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

    def test_legacy_import_resolves_to_canonical_simulator(self):
        from npe_oddrin.simulator import MortalitySimulator as LegacySimulator

        self.assertIs(LegacySimulator, MortalitySimulator)

    def test_public_script_tree_contains_no_phase_entry_points(self):
        scripts = PROJECT_ROOT / "scripts"
        self.assertFalse(list(scripts.glob("phase*")))
        self.assertGreater(len(list((PROJECT_ROOT / "legacy").glob("phase*.py"))), 100)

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


if __name__ == "__main__":
    unittest.main()
