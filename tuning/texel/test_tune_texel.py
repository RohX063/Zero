import math
import unittest

import numpy as np

from tune_texel import objective_and_gradient, source_weight


class TexelOptimizerTests(unittest.TestCase):
    def test_pre_fix_source_is_excluded(self):
        weight, category = source_weight("lichess_broadcast,zero_r35_vs_r34_pre_repetition_fix")
        self.assertEqual(weight, 0.0)
        self.assertEqual(category, "excluded_pre_repetition_fix")

    def test_broadcast_has_primary_weight(self):
        self.assertEqual(source_weight("lichess_broadcast_2026")[0], 1.0)

    def test_standard_is_supplementary(self):
        self.assertEqual(source_weight("lichess_standard_rated_2013")[0], 0.25)

    def test_analytic_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(20261103)
        x = rng.normal(0.0, 80.0, size=(50, 6))
        y = rng.uniform(0.0, 1.0, size=50)
        w = rng.uniform(0.1, 1.0, size=50)
        params = np.log(np.array([1.1, 0.9, 1.2, 0.8, 1.3, 0.95]))
        loss, gradient = objective_and_gradient(params, x, y, w, 0.001)

        eps = 1e-6
        numeric = np.empty_like(params)
        for i in range(len(params)):
            p1 = params.copy()
            p2 = params.copy()
            p1[i] += eps
            p2[i] -= eps
            f1 = objective_and_gradient(p1, x, y, w, 0.001)[0]
            f2 = objective_and_gradient(p2, x, y, w, 0.001)[0]
            numeric[i] = (f1 - f2) / (2.0 * eps)

        np.testing.assert_allclose(gradient, numeric, rtol=2e-4, atol=2e-7)

if __name__ == "__main__":
    unittest.main()
