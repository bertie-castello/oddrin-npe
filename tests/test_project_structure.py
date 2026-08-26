"""Regression tests for the reorganized public project layer."""

from __future__ import annotations

import csv
import json
import unittest

import numpy as np

from scripts.audit_registry import audit as audit_registry
from scripts.audit_scripts import audit as audit_scripts
from oddrin_npe.core.config import DATA_DIR, PROJECT_ROOT
from oddrin_npe.core.evaluation import METRIC_DEFINITIONS, crps_ensemble
from oddrin_npe.core.model_registry import load_registry, model_output_dir


class ProjectStructureTests(unittest.TestCase):
    def test_registry_ids_and_scopes_are_valid(self):
        registry = load_registry()
        self.assertGreaterEqual(len(registry["models"]), 48)
        self.assertEqual(len(registry["models"]), len(registry["by_id"]))
        self.assertEqual(registry["by_id"]["student_t_npe"]["status"], "selected")

    def test_compatibility_import_and_new_paths_resolve_together(self):
        import npe_oddrin.config as legacy
        import oddrin_npe.core.config as current

        self.assertEqual(legacy.DATA_DIR, current.DATA_DIR)
        self.assertEqual(DATA_DIR, PROJECT_ROOT / "data" / "processed" / "oddrin")
        self.assertEqual(
            model_output_dir("student_t_npe"),
            PROJECT_ROOT / "outputs" / "models" / "student_t_npe")

    def test_crps_known_two_draw_case(self):
        observed = np.array([1.0])
        prediction = np.array([[0.0], [2.0]])
        self.assertAlmostEqual(float(crps_ensemble(observed, prediction)[0]), 0.5)

    def test_metric_definitions_cover_headline_scores(self):
        names = {row["metric"] for row in METRIC_DEFINITIONS}
        self.assertTrue({
            "CRPS", "C", "T", "Z", "S", "twCRPS@100", "Variogram",
            "Zero-fraction CRPS", "Gate delta", "Randomized PIT",
        } <= names)

    def test_comparison_has_one_row_per_registered_model(self):
        path = PROJECT_ROOT / "outputs" / "comparison" / "all_models.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            {row["model_id"] for row in rows}, set(load_registry()["by_id"]))
        self.assertFalse(any(row["metric_source"] == "not available" for row in rows))

        abc = next(row for row in rows if row["model_id"] == "abc_smc")
        self.assertEqual(abc["metric_source"], "standardized predictive re-evaluation")
        self.assertEqual(abc["comparison_eligible"], "True")
        self.assertEqual(abc["evaluation_protocol"], "mortality-v2-nonempty-polygons")
        self.assertEqual(int(float(abc["event_n"])), 57)
        self.assertEqual(int(float(abc["polygon_n"])), 579)
        self.assertEqual(int(float(abc["structurally_empty_polygons"])), 70)
        self.assertIn("displacement", abc["conditioning_outcomes"])

        comparable = [row for row in rows if row["comparison_eligible"] == "True"]
        self.assertGreater(len(comparable), 1)
        self.assertEqual({row["evaluation_seed"] for row in comparable}, {"20260821"})
        self.assertEqual(
            {row["evaluation_protocol"] for row in comparable},
            {"mortality-v2-nonempty-polygons"},
        )
        self.assertEqual({int(float(row["event_n"])) for row in comparable}, {57})
        self.assertEqual({int(float(row["polygon_n"])) for row in comparable}, {579})
        self.assertEqual(
            {int(float(row["structurally_empty_polygons"])) for row in comparable},
            {70},
        )

    def test_reproduction_audit_and_per_model_provenance_are_complete(self):
        path = PROJECT_ROOT / "outputs" / "comparison" / "reproduction_audit.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = set(load_registry()["by_id"])
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({row["model_id"] for row in rows}, expected)
        self.assertTrue(all(row["provenance_status"] == "PASS" for row in rows))
        for row in rows:
            record = json.loads((PROJECT_ROOT / row["provenance_path"]).read_text())
            self.assertEqual(record["model"]["id"], row["model_id"])
            self.assertEqual(record["verification"]["status"], "PASS")
            self.assertGreater(record["preserved_artifacts"]["count"], 0)

    def test_execution_audit_covers_all_models_and_replays_four_core_models(self):
        path = PROJECT_ROOT / "outputs" / "comparison" / "execution_smoke_audit.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = set(load_registry()["by_id"])
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({row["model_id"] for row in rows}, expected)
        self.assertTrue(all(row["verification_status"] == "PASS" for row in rows))
        self.assertEqual(sum(row["core_seed_replay"] == "PASS" for row in rows), 4)
        report = json.loads(
            (PROJECT_ROOT / "outputs" / "comparison" / "execution_smoke_audit.json").read_text()
        )
        self.assertEqual(report["summary"]["initialized_targets"], 30)
        self.assertEqual(report["summary"]["failed_targets"], 0)

    def test_artifact_index_has_one_source_per_model_view(self):
        path = PROJECT_ROOT / "outputs" / "artifact_index.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = [(row["model_id"], row["view_path"]) for row in rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_registry_contract_audit_passes_every_model(self):
        frame, summary = audit_registry()
        self.assertEqual(summary["models"], len(load_registry()["models"]))
        self.assertEqual(summary["failed"], 0)
        self.assertTrue(frame["audit_status"].eq("PASS").all())

    def test_active_script_layer_has_no_exact_duplicates(self):
        _, summary = audit_scripts()
        self.assertEqual(summary["active_exact_duplicate_rows"], 0)


if __name__ == "__main__":
    unittest.main()
