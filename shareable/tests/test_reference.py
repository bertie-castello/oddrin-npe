"""Unit tests for the frozen ABC-SMC reference adapter."""

from __future__ import annotations

import unittest

import numpy as np

from oddrin_npe.core.reference import (
    ABC_JOINT_PARAMETER_INDEX,
    ABC_MORTALITY_PARAMETER_INDEX,
    _sample_abc_particles,
    _sample_abc_mortality_particles,
)


class ABCReferenceTests(unittest.TestCase):
    def test_final_population_is_reordered_and_sampled_reproducibly(self):
        particles = np.zeros((3, 19, 4), dtype=float)
        particles[1, :, 2] = np.arange(19, dtype=float) + 100.0
        archive = {
            "essstore": np.array([10.0, 9.0, 8.0, np.nan]),
            "Omega_sample_phys": particles,
            "W": np.array(
                [
                    [1.0, 1.0, 0.0, np.nan],
                    [0.0, 0.0, 1.0, np.nan],
                    [0.0, 0.0, 0.0, np.nan],
                ]
            ),
        }

        first, metadata = _sample_abc_mortality_particles(
            archive, draws=5, seed=17
        )
        second, _ = _sample_abc_mortality_particles(archive, draws=5, seed=17)
        expected = 100.0 + np.asarray(ABC_MORTALITY_PARAMETER_INDEX)

        np.testing.assert_array_equal(first.numpy(), np.tile(expected, (5, 1)))
        np.testing.assert_array_equal(first.numpy(), second.numpy())
        self.assertEqual(metadata["posterior_step"], 2)
        self.assertEqual(metadata["posterior_draws"], 5)

    def test_nonpositive_draw_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "draws must be positive"):
            _sample_abc_mortality_particles({}, draws=0, seed=0)

    def test_joint_mapping_covers_all_19_archive_parameters_once(self):
        self.assertEqual(len(ABC_JOINT_PARAMETER_INDEX), 19)
        self.assertEqual(set(ABC_JOINT_PARAMETER_INDEX), set(range(19)))
        particles = np.arange(19, dtype=float).reshape(1, 19, 1)
        posterior, metadata = _sample_abc_particles(
            {
                "essstore": np.array([1.0]),
                "Omega_sample_phys": particles,
                "W": np.ones((1, 1)),
            },
            draws=2,
            seed=0,
            parameter_index=ABC_JOINT_PARAMETER_INDEX,
        )
        expected = np.asarray(ABC_JOINT_PARAMETER_INDEX, dtype=float)
        np.testing.assert_array_equal(posterior.numpy(), np.tile(expected, (2, 1)))
        self.assertEqual(metadata["parameter_index"], list(ABC_JOINT_PARAMETER_INDEX))


if __name__ == "__main__":
    unittest.main()
