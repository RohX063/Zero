#!/usr/bin/env python3
"""Unit tests for ZERO Big Texel V1.0 optimizer mathematics and provenance."""
from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("big_texel_optimizer", HERE / "tune_big_texel_v1.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

spec_extract = importlib.util.spec_from_file_location("big_texel_extract", HERE / "extract_big_features.py")
extract_module = importlib.util.module_from_spec(spec_extract)
assert spec_extract.loader is not None
spec_extract.loader.exec_module(extract_module)


class BigTexelOptimizerTests(unittest.TestCase):
    def test_source_priority_for_merged_positions(self) -> None:
        classify = extract_module.classify_source
        self.assertEqual(classify("lichess_broadcast_2026,zero_r35_pre_repetition_fix"), 1)
        self.assertEqual(classify("lichess_standard_rated_2013,zero_r34_clean_vs_r34"), 2)
        self.assertEqual(classify("zero_r34_clean_vs_r34,zero_r35_pre_repetition_fix"), 3)
        self.assertEqual(classify("zero_r35_pre_repetition_fix"), 4)
        self.assertEqual(classify("unknown"), 5)

    def test_source_weights(self) -> None:
        self.assertEqual(module.source_weight(1), 1.0)
        self.assertEqual(module.source_weight(2), 0.25)
        self.assertEqual(module.source_weight(3), 0.20)
        self.assertEqual(module.source_weight(4), 0.0)
        self.assertEqual(module.source_weight(5), 0.0)

    def test_analytic_gradient_matches_central_difference(self) -> None:
        rng = np.random.default_rng(20261115)
        rows = 64
        cols = module.FEATURE_COUNT
        dense = rng.normal(0.0, 0.25, size=(rows, cols))
        dense[rng.random((rows, cols)) < 0.70] = 0.0
        x = csr_matrix(dense)
        source = np.resize(np.array([1, 2, 3, 4], dtype=np.uint8), rows)
        weights = np.fromiter((module.source_weight(code) for code in source), dtype=np.float64)
        dataset = {
            "x": x,
            "y": rng.choice([0.0, 0.5, 1.0], size=rows),
            "weights": weights,
            "v01_eval": rng.normal(0.0, 150.0, size=rows),
        }
        anchor = rng.normal(0.0, 10.0, size=cols)
        scales = np.maximum(1.0, np.abs(anchor) * 0.1)
        variables = rng.normal(0.0, 0.03, size=cols + 1)
        args = (dataset, anchor, scales, 1e-3, 1e-3, 0.1, 1e-4)
        loss, analytic = module.objective_and_gradient(variables, *args)
        self.assertTrue(math.isfinite(loss))
        indices = [0, 6, 8, 23, 54, 73, 74, 85, 87, 88, 99, 100, 171, 323, 324]
        for index in indices:
            epsilon = 1e-6
            plus = variables.copy()
            minus = variables.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            f_plus = module.objective_and_gradient(plus, *args)[0]
            f_minus = module.objective_and_gradient(minus, *args)[0]
            numerical = (f_plus - f_minus) / (2.0 * epsilon)
            self.assertAlmostEqual(analytic[index], numerical, delta=2e-6,
                                   msg=f"gradient mismatch at variable {index}")

    def test_pst_smoothness_edges_are_in_range(self) -> None:
        edges = module.pst_neighbor_edges()
        self.assertGreater(edges.shape[0], 0)
        self.assertEqual(edges.shape[1], 2)
        self.assertTrue(np.all(edges >= 100))
        self.assertTrue(np.all(edges < 324))


if __name__ == "__main__":
    unittest.main(verbosity=2)
