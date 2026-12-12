"""Tests for the metrics, the splitters and the cross-validation loop."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.evaluate import cross_validate, kfold_indices, train_valid_split  # noqa: E402
from covid.metrics import mae, r2_score_value, rmse  # noqa: E402
from covid.model import LinearRegression  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_rmse_known_value(self) -> None:
        self.assertAlmostEqual(rmse([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]), np.sqrt(4 / 3))

    def test_rmse_of_perfect_prediction_is_zero(self) -> None:
        self.assertEqual(rmse([1.0, 2.0], [1.0, 2.0]), 0.0)

    def test_mae_known_value(self) -> None:
        self.assertAlmostEqual(mae([1.0, 2.0], [2.0, 4.0]), 1.5)

    def test_r2_perfect_is_one(self) -> None:
        self.assertAlmostEqual(r2_score_value([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)

    def test_r2_of_mean_prediction_is_zero(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(r2_score_value(y, np.full_like(y, y.mean())), 0.0)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            rmse([1.0, 2.0], [1.0])

    def test_empty_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            rmse([], [])

    def test_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            rmse([1.0, np.nan], [1.0, 2.0])

    def test_constant_target_r2_raises(self) -> None:
        with self.assertRaises(ValueError):
            r2_score_value([2.0, 2.0], [2.0, 2.0])


class SplitTests(unittest.TestCase):
    def test_split_is_disjoint_and_complete(self) -> None:
        train_idx, valid_idx = train_valid_split(100, valid_ratio=0.2, seed=3)
        self.assertEqual(len(train_idx) + len(valid_idx), 100)
        self.assertEqual(len(set(train_idx) & set(valid_idx)), 0)
        self.assertEqual(len(set(train_idx) | set(valid_idx)), 100)

    def test_split_is_deterministic_for_a_seed(self) -> None:
        a = train_valid_split(50, 0.2, seed=11)
        b = train_valid_split(50, 0.2, seed=11)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_different_seeds_give_different_splits(self) -> None:
        a = train_valid_split(50, 0.2, seed=1)
        b = train_valid_split(50, 0.2, seed=2)
        self.assertFalse(np.array_equal(np.sort(a[1]), np.sort(b[1])))

    def test_invalid_ratio_raises(self) -> None:
        for bad in (0.0, 1.0, -0.5):
            with self.assertRaises(ValueError):
                train_valid_split(10, valid_ratio=bad)

    def test_kfold_covers_every_row_once(self) -> None:
        pairs = kfold_indices(97, k=5, seed=0)
        self.assertEqual(len(pairs), 5)
        valid = np.concatenate([v for _, v in pairs])
        self.assertEqual(sorted(valid.tolist()), list(range(97)))
        for train_idx, valid_idx in pairs:
            self.assertEqual(len(set(train_idx) & set(valid_idx)), 0)
            self.assertEqual(len(train_idx) + len(valid_idx), 97)

    def test_kfold_invalid_k_raises(self) -> None:
        with self.assertRaises(ValueError):
            kfold_indices(10, k=1)
        with self.assertRaises(ValueError):
            kfold_indices(10, k=11)


class CrossValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(80, 2))
        self.y = 3.0 * self.X[:, 0] - self.X[:, 1] + 1.0

    def test_returns_one_score_per_fold(self) -> None:
        result = cross_validate(lambda: LinearRegression(), self.X, self.y, k=4, seed=0)
        self.assertEqual(len(result.fold_rmse), 4)
        self.assertEqual(result.oof_predictions.shape, self.y.shape)
        self.assertTrue(np.isfinite(result.oof_predictions).all())

    def test_is_deterministic(self) -> None:
        a = cross_validate(lambda: LinearRegression(), self.X, self.y, k=4, seed=5)
        b = cross_validate(lambda: LinearRegression(), self.X, self.y, k=4, seed=5)
        self.assertEqual(a.fold_rmse, b.fold_rmse)

    def test_linear_problem_is_solved_almost_perfectly(self) -> None:
        result = cross_validate(lambda: LinearRegression(), self.X, self.y, k=4, seed=0)
        self.assertLess(result.mean_rmse, 1e-8)

    def test_feature_selection_runs(self) -> None:
        result = cross_validate(
            lambda: LinearRegression(), self.X, self.y, k=3, seed=0, top_k=1
        )
        self.assertTrue(np.isfinite(result.mean_rmse))

    def test_mismatched_shapes_raise(self) -> None:
        with self.assertRaises(ValueError):
            cross_validate(lambda: LinearRegression(), self.X, self.y[:-1], k=3)


if __name__ == "__main__":
    unittest.main()
