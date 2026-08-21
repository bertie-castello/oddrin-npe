"""Synthetic-only tests for the read-only Phase21 completion auditor."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from npe_oddrin.phase21_audit import (
    AuditError, FORECAST_KEYS, audit_scores_exact, cell_paths, grid_cells,
    scan_inventory, validate_inventory,
)


class Phase21CompletionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.output = root / "outputs"
        self.cache = root / "cache"
        self.output.mkdir()
        self.cache.mkdir()
        self.aggregate = self.output / "phase21_crosssplit_aggregate_v3.json"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _touch(path: Path, timestamp_ns: int):
        path.write_bytes(b"synthetic")
        os.utime(path, ns=(timestamp_ns, timestamp_ns))

    def _complete_forecasts(self, timestamp_ns=100):
        for cell in grid_cells():
            paths = cell_paths(self.output, self.cache, cell)
            for key in FORECAST_KEYS:
                self._touch(paths[key], timestamp_ns)

    def test_expected_grid_and_inventory_counts(self):
        self.assertEqual(len(grid_cells()), 18)
        self._complete_forecasts()
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        summary = validate_inventory(inventory, "forecast")
        self.assertEqual(summary["complete_forecasts"], 18)
        self.assertEqual(len(inventory.forecast_files), 162)
        self.assertEqual(summary["complete_scores"], 0)

    def test_early_score_fails_closed(self):
        cell = grid_cells()[0]
        self._touch(cell_paths(self.output, self.cache, cell)["score"], 200)
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        with self.assertRaisesRegex(AuditError, "before all 18 forecasts"):
            validate_inventory(inventory, "progress")

    def test_global_mtime_firewall(self):
        self._complete_forecasts(timestamp_ns=200)
        for cell in grid_cells():
            self._touch(cell_paths(self.output, self.cache, cell)["score"], 100)
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        with self.assertRaisesRegex(AuditError, "mtime firewall"):
            validate_inventory(inventory, "scores")

    def test_scores_after_all_forecasts_pass_inventory(self):
        self._complete_forecasts(timestamp_ns=100)
        for cell in grid_cells():
            self._touch(cell_paths(self.output, self.cache, cell)["score"], 200)
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        summary = validate_inventory(inventory, "scores")
        self.assertEqual(summary["complete_scores"], 18)

    def test_unexpected_or_partial_artifact_fails_completion(self):
        self._touch(self.output / "phase21v3_unplanned.tmp", 100)
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        with self.assertRaisesRegex(AuditError, "unexpected"):
            validate_inventory(inventory, "progress")
        (self.output / "phase21v3_unplanned.tmp").unlink()
        first = cell_paths(self.output, self.cache, grid_cells()[0])
        self._touch(first["gate"], 100)
        inventory = scan_inventory(self.output, self.cache, self.aggregate)
        with self.assertRaisesRegex(AuditError, "only 0/18"):
            validate_inventory(inventory, "forecast")
        self.assertEqual(inventory.cells[grid_cells()[0]]["status"], "gate_only")

    def test_outcome_recomputation_requires_explicit_authorization(self):
        with self.assertRaisesRegex(AuditError, "explicit allow_outcomes"):
            audit_scores_exact(
                allow_outcomes=False, plan_path=Path("absent"),
                root=Path("absent"), output_dir=self.output,
                cache_dir=self.cache, aggregate_path=self.aggregate,
                student_bank=Path("absent"))


if __name__ == "__main__":
    unittest.main()
