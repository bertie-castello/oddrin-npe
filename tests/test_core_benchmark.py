"""Regression tests for partial and seed-specific benchmark summaries."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

from scripts.bootstrap_core_model_comparison import _bootstrap_interval
from scripts import evaluate_models
from oddrin_npe.benchmarks import core_models
from oddrin_npe.benchmarks import multiseed
from oddrin_npe.core.evaluation import score_multivariate_predictions


class CoreBenchmarkSummaryTests(unittest.TestCase):
    def test_multivariate_polygon_crps_can_be_equal_weighted_by_event(self):
        observation = {
            "log_obs": torch.tensor([0.0, 2.0, 4.0, 0.0, 0.0]),
            "event_index": torch.tensor([0, 0, 1, 0, 0]),
            "impact_index": torch.tensor([0, 0, 0, 1, 2]),
            "usable": torch.ones(5, dtype=torch.bool),
            "train": torch.zeros(5, dtype=torch.bool),
        }
        events = [SimpleNamespace(flag="Test"), SimpleNamespace(flag="Test")]
        total = torch.zeros((2, 3))
        available = torch.ones((2, 3), dtype=torch.bool)
        with (
            mock.patch(
                "oddrin_npe.core.data.multi_observed_vectors",
                return_value=observation,
            ),
            mock.patch(
                "oddrin_npe.core.data.multi_event_totals",
                return_value=(total, available),
            ),
        ):
            scores = score_multivariate_predictions(
                events,
                [],
                np.zeros((2, 2, 3)),
                np.zeros((2, 5)),
            )

        mortality = scores["impacts"]["mortality"]
        self.assertAlmostEqual(mortality["polygon"]["crps"], 2.0)
        self.assertAlmostEqual(mortality["polygon_crps_equal_event"], 2.5)

    def test_benchmark_training_ceiling_is_not_the_trainer_legacy_default(self):
        import inspect

        run_default = inspect.signature(core_models.run_benchmark).parameters[
            "max_epochs"
        ].default
        fit_default = inspect.signature(core_models.run_npe).parameters[
            "max_epochs"
        ].default
        self.assertEqual((run_default, fit_default), (600, 600))

    def test_model_seed_is_set_before_embedding_construction(self) -> None:
        spec = core_models.RunSpec(
            "multivariate_gaussian", 100, "pooled_across_impacts"
        )
        fake_embedding = torch.nn.Linear(2, 2)
        fake_definition = mock.Mock(scope="multivariate", parameter_names=("x",))
        data = {"available": object()}

        def embedding_factory(*args, **kwargs):
            return torch.nn.Linear(2, 2)

        with (
            mock.patch.object(core_models, "get_model", return_value=fake_definition),
            mock.patch.object(
                core_models, "MultiEmbedding", side_effect=embedding_factory,
            ) as embedding_mock,
            mock.patch.object(core_models, "ParamTransform", return_value=mock.Mock()),
            mock.patch.object(
                core_models, "NPEModel", return_value=fake_embedding,
            ) as model_mock,
            mock.patch.object(core_models, "_bounds", return_value={}),
        ):
            torch.manual_seed(999)
            core_models._build_model([], [], data, spec, trial_seed=17)
            after_first = torch.rand(4)
            torch.manual_seed(12345)
            core_models._build_model([], [], data, spec, trial_seed=17)
            after_second = torch.rand(4)

        torch.testing.assert_close(after_first, after_second)
        self.assertEqual(embedding_mock.call_args.kwargs["d_out"], 128)
        self.assertEqual(model_mock.call_args.kwargs["d_ctx"], 128)

    def test_clustered_bootstrap_preserves_polygon_groups(self) -> None:
        indices = torch.tensor([[0, 1], [0, 0], [1, 1]]).numpy()
        rows = _bootstrap_interval(
            event_delta=torch.tensor([-1.0, 1.0]).numpy(),
            polygon_delta=torch.tensor([-2.0, -2.0, 3.0]).numpy(),
            polygon_event=torch.tensor([0, 0, 1]).numpy(),
            event_ids=torch.tensor([0, 1]).numpy(),
            bootstrap_indices=indices,
        )
        self.assertEqual([row["level"] for row in rows], ["event", "polygon"])
        self.assertAlmostEqual(rows[0]["delta_vs_abc"], 0.0)
        self.assertAlmostEqual(rows[1]["delta_vs_abc"], -1.0 / 3.0)
        self.assertEqual(rows[0]["n_units"], 2)
        self.assertEqual(rows[1]["n_units"], 3)

    def test_all_models_attachment_promotes_only_matching_budget_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Path(temporary)
            seed0 = pd.DataFrame([
                {
                    "run_id": "g245-s0", "model_id": "multivariate_gaussian",
                    "encoder": "pooled_across_impacts", "bank_size": 245_760,
                    "trial_seed": 0, "predictive_draws": 1000,
                    "mortality_event_crps": 0.30, "mortality_polygon_crps": 0.07,
                },
                {
                    "run_id": "t245-s0", "model_id": "multivariate_student_t",
                    "encoder": "pooled_across_impacts", "bank_size": 245_760,
                    "trial_seed": 0, "predictive_draws": 1000,
                    "mortality_event_crps": 0.35, "mortality_polygon_crps": 0.071,
                },
            ])
            seed0.to_csv(comparison / "core_model_benchmark_seed0.csv", index=False)
            multiseed_frame = pd.DataFrame([
                {
                    "result_type": kind, "model_id": model,
                    "encoder": "pooled_across_impacts", "bank_size": budget,
                    "seed_list": "0,1,2", "predictive_draws": 3000,
                    "mortality_event_crps": event,
                    "mortality_polygon_crps": polygon,
                    "mortality_event_crps_seed_sd": sd,
                    "mortality_polygon_crps_seed_sd": sd,
                }
                for model, budget, values in (
                    ("multivariate_gaussian", 245_760,
                     (("seed_mean", 0.315, 0.071, 0.01),
                      ("seed_ensemble", 0.311, 0.070, float("nan")))),
                    ("multivariate_student_t", 524_288,
                     (("seed_mean", 0.335, 0.069, 0.003),
                      ("seed_ensemble", 0.334, 0.069, float("nan")))),
                )
                for kind, event, polygon, sd in values
            ])
            multiseed_frame.to_csv(
                comparison / "core_model_benchmark_all_seeds.csv", index=False
            )
            canonical = pd.DataFrame([
                {
                    "model_id": "multivariate_gaussian_245k",
                    "simulation_budget": 245_760, "event_crps": 9.0,
                    "polygon_crps": 9.0, "metric_source": "old",
                    "source_artifacts": "old", "predictive_draws": 1,
                },
                {
                    "model_id": "multivariate_student_t_245k",
                    "simulation_budget": 245_760, "event_crps": 8.0,
                    "polygon_crps": 8.0, "metric_source": "old",
                    "source_artifacts": "old", "predictive_draws": 1,
                },
            ])

            with mock.patch.object(evaluate_models, "COMPARISON_DIR", comparison):
                attached = evaluate_models._attach_core_benchmark(canonical)

            gaussian = attached.iloc[0]
            student = attached.iloc[1]
            self.assertAlmostEqual(gaussian["event_crps"], 0.311)
            self.assertEqual(
                gaussian["metric_source"],
                "controlled three-seed predictive ensemble",
            )
            self.assertAlmostEqual(student["event_crps"], 0.35)
            self.assertEqual(student["benchmark_multiseed_bank_size"], 524_288)
            self.assertAlmostEqual(
                student["benchmark_ensemble_mortality_event_crps"], 0.334
            )

    def test_univariate_only_summary_and_seed_specific_publish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "core_models_seed1"
            run_dir = root / "runs" / "univariate_gaussian__seed1"
            run_dir.mkdir(parents=True)
            metrics = {
                "scope": "univariate",
                "model_id": "univariate_gaussian",
                "inference": "NPE",
                "encoder": "hierarchical_mortality",
                "bank_size": 61_440,
                "mortality_event_crps": 0.3,
                "mortality_polygon_crps": 0.06,
            }
            (run_dir / "metrics.json").write_text(json.dumps(metrics))
            published = base / "comparison"

            with mock.patch.object(core_models, "COMPARISON_DIR", published):
                frame = core_models.write_summary(root)

            self.assertEqual(len(frame), 1)
            self.assertTrue((root / "crps_by_bank_size.png").is_file())
            self.assertTrue(
                (published / "core_model_benchmark_seed1.csv").is_file()
            )
            self.assertFalse(
                (published / "core_model_benchmark_seed0.csv").exists()
            )

    def test_multiseed_summary_scores_equal_weight_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            roots = []
            for seed, crps in ((0, 0.30), (1, 0.34)):
                root = base / f"core_models_seed{seed}"
                roots.append(root)
                run_id = (
                    "univariate_gaussian__hierarchical_mortality"
                    f"__n61440__seed{seed}"
                )
                run_dir = root / "runs" / run_id
                run_dir.mkdir(parents=True)
                metrics = {
                    "schema": "test",
                    "run_id": run_id,
                    "status": "complete",
                    "model_id": "univariate_gaussian",
                    "label": "Gaussian NPE",
                    "inference": "NPE",
                    "scope": "univariate",
                    "error_distribution": "Gaussian",
                    "encoder": "hierarchical_mortality",
                    "bank_size": 61_440,
                    "bank_fraction_of_abc": 61_440 / 2_500_000,
                    "trial_seed": seed,
                    "training_seed": seed + 10,
                    "posterior_seed": seed + 20,
                    "predictive_draws": 2,
                    "training_minutes": 1.0,
                    "mortality_event_n": 1,
                    "mortality_event_crps": crps,
                    "mortality_event_coverage90": 0.9,
                    "mortality_event_residual_mean": 0.0,
                    "mortality_polygon_n": 1,
                    "mortality_polygon_crps": crps / 2,
                    "mortality_polygon_coverage90": 0.9,
                    "mortality_polygon_residual_mean": 0.0,
                }
                (run_dir / "metrics.json").write_text(json.dumps(metrics))
                torch.save(
                    {
                        "total_log": torch.full((2, 1), float(seed)),
                        "polygon_log": torch.full((2, 1), float(seed)),
                    },
                    run_dir / "predictive.pt",
                )

            score = {
                "event": {
                    "n": 1, "crps": 0.28, "coverage90": 1.0,
                    "residual_mean": -0.1,
                },
                "polygon_nonempty": {
                    "n": 1, "crps": 0.14, "coverage90": 1.0,
                    "residual_mean": -0.1,
                },
            }
            destination = base / "combined"
            with (
                mock.patch.object(multiseed, "load_events_cached", return_value=[]),
                mock.patch.object(
                    multiseed, "score_mortality_predictions", return_value=score
                ),
            ):
                frame = multiseed.write_multiseed_summary(
                    roots, output_root=destination, publish=False
                )

            mean = frame.loc[frame["result_type"].eq("seed_mean")].iloc[0]
            ensemble = frame.loc[frame["result_type"].eq("seed_ensemble")].iloc[0]
            self.assertAlmostEqual(mean["mortality_event_crps"], 0.32)
            self.assertAlmostEqual(
                mean["mortality_event_crps_seed_sd"], 0.04 / (2 ** 0.5)
            )
            self.assertEqual(ensemble["predictive_draws"], 4)
            self.assertAlmostEqual(ensemble["mortality_event_crps"], 0.28)
            self.assertTrue(
                (destination / "core_model_benchmark_all_seeds.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
