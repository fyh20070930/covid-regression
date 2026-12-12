"""Tests for the standard scaler and the correlation selector."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.features import CorrelationSelector, StandardScaler  # noqa: E402


class StandardScalerTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.normal(loc=(3.0, -2.0), scale=(2.0, 0.5), size=(50, 2))

    def test_transform_has_zero_mean_and_unit_variance(self) -> None:
        scaled = StandardScaler().fit_transform(self.X)
        np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), 1.0, atol=1e-12)

    def test_fit_uses_only_the_given_data(self) -> None:
        scaler = StandardScaler().fit(self.X[:20])
        np.testing.assert_allclose(scaler.mean_, self.X[:20].mean(axis=0))

    def test_constant_column_is_not_divided_by_zero(self) -> None:
        X = np.column_stack([np.ones(10), np.arange(10.0)])
        scaled = StandardScaler().fit_transform(X)
        self.assertTrue(np.isfinite(scaled).all())
        np.testing.assert_allclose(scaled[:, 0], 0.0)

    def test_inverse_transform_roundtrip(self) -> None:
        scaler = StandardScaler().fit(self.X)
        np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(self.X)), self.X)

    def test_transform_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            StandardScaler().transform(self.X)

    def test_wrong_number_of_columns_raises(self) -> None:
        scaler = StandardScaler().fit(self.X)
        with self.assertRaises(ValueError):
            scaler.transform(np.zeros((3, 5)))

    def test_nan_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            StandardScaler().fit(np.array([[1.0, np.nan]]))


class CorrelationSelectorTests(unittest.TestCase):
    def test_keeps_the_most_correlated_feature(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 4))
        y = 5.0 * X[:, 2] + 0.01 * rng.normal(size=200)
        selector = CorrelationSelector(1).fit(X, y)
        self.assertEqual(list(selector.indices_), [2])

    def test_selected_names_match_indices(self) -> None:
        X = np.column_stack([np.arange(20.0), -np.arange(20.0), np.ones(20)])
        y = np.arange(20.0)
        names = ("a", "b", "c")
        selector = CorrelationSelector(2).fit(X, y)
        self.assertEqual(selector.selected_names(names), ["a", "b"])

    def test_k_is_capped_at_number_of_features(self) -> None:
        X = np.arange(30.0).reshape(10, 3)
        selector = CorrelationSelector(10).fit(X, np.arange(10.0))
        self.assertEqual(selector.transform(X).shape[1], 3)

    def test_transform_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            CorrelationSelector(2).transform(np.zeros((3, 2)))

    def test_invalid_k_raises(self) -> None:
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                CorrelationSelector(bad)  # type: ignore[arg-type]

    def test_constant_target_raises(self) -> None:
        with self.assertRaises(ValueError):
            CorrelationSelector(1).fit(np.ones((5, 2)), np.ones(5))

    def test_constant_feature_gets_zero_score(self) -> None:
        X = np.column_stack([np.ones(10), np.arange(10.0)])
        selector = CorrelationSelector(1).fit(X, np.arange(10.0))
        self.assertEqual(list(selector.indices_), [1])
        self.assertLess(abs(selector.scores_[0]), 1e-12)

    def test_support_mask(self) -> None:
        X = np.eye(4)
        selector = CorrelationSelector(2).fit(X, np.array([0.0, 0.0, 1.0, 2.0]))
        self.assertEqual(int(selector.get_support().sum()), 2)


if __name__ == "__main__":
    unittest.main()
