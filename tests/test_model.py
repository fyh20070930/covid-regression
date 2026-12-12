"""Tests for the closed-form and gradient-descent linear regressors."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.model import GradientDescentRegressor, LinearRegression  # noqa: E402


class LinearRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(120, 3))
        self.y = 2.0 * self.X[:, 0] - 3.0 * self.X[:, 1] + 0.5 * self.X[:, 2] + 4.0

    def test_recovers_exact_coefficients_on_noise_free_data(self) -> None:
        model = LinearRegression().fit(self.X, self.y)
        np.testing.assert_allclose(model.coef_, [2.0, -3.0, 0.5], atol=1e-10)
        self.assertAlmostEqual(model.intercept_, 4.0, places=10)

    def test_predictions_are_exact_on_training_rows(self) -> None:
        y_pred = LinearRegression().fit(self.X, self.y).predict(self.X)
        np.testing.assert_allclose(y_pred, self.y, atol=1e-9)

    def test_ridge_shrinks_the_norm_of_the_coefficients(self) -> None:
        plain = LinearRegression(l2=0.0).fit(self.X, self.y)
        ridge = LinearRegression(l2=50.0).fit(self.X, self.y)
        self.assertLess(np.linalg.norm(ridge.coef_), np.linalg.norm(plain.coef_))

    def test_extreme_ridge_pushes_coefficients_towards_zero(self) -> None:
        model = LinearRegression(l2=1e7).fit(self.X, self.y)
        self.assertLess(np.abs(model.coef_).max(), 1e-3)

    def test_no_intercept_model_has_zero_intercept(self) -> None:
        model = LinearRegression(fit_intercept=False).fit(self.X, self.y)
        self.assertEqual(model.intercept_, 0.0)

    def test_negative_l2_raises(self) -> None:
        with self.assertRaises(ValueError):
            LinearRegression(l2=-1.0)

    def test_predict_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            LinearRegression().predict(self.X)

    def test_predict_with_wrong_feature_count_raises(self) -> None:
        model = LinearRegression().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.predict(np.zeros((5, 7)))

    def test_nan_input_raises(self) -> None:
        X = self.X.copy()
        X[0, 0] = np.nan
        with self.assertRaises(ValueError):
            LinearRegression().fit(X, self.y)

    def test_single_sample_raises(self) -> None:
        with self.assertRaises(ValueError):
            LinearRegression().fit(np.ones((1, 3)), np.ones(1))


class GradientDescentTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 2))
        self.X = (X - X.mean(axis=0)) / X.std(axis=0)
        self.y = 1.5 * self.X[:, 0] - 0.75 * self.X[:, 1] + 2.0

    def test_converges_to_the_closed_form_solution(self) -> None:
        closed = LinearRegression().fit(self.X, self.y)
        gd = GradientDescentRegressor(lr=0.1, epochs=3000, tol=1e-12).fit(self.X, self.y)
        np.testing.assert_allclose(gd.coef_, closed.coef_, atol=5e-3)
        self.assertAlmostEqual(gd.intercept_, closed.intercept_, delta=5e-3)

    def test_loss_history_decreases(self) -> None:
        model = GradientDescentRegressor(lr=0.05, epochs=300).fit(self.X, self.y)
        history = model.loss_history_
        self.assertGreater(len(history), 10)
        self.assertLess(history[-1], history[0])
        self.assertTrue(np.isfinite(history).all())

    def test_ridge_penalty_changes_the_solution(self) -> None:
        plain = GradientDescentRegressor(l2=0.0, lr=0.1, epochs=500).fit(self.X, self.y)
        ridge = GradientDescentRegressor(l2=5.0, lr=0.1, epochs=500).fit(self.X, self.y)
        self.assertLess(np.linalg.norm(ridge.coef_), np.linalg.norm(plain.coef_))

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            GradientDescentRegressor(lr=0.0)
        with self.assertRaises(ValueError):
            GradientDescentRegressor(epochs=0)

    def test_predict_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            GradientDescentRegressor().predict(self.X)


if __name__ == "__main__":
    unittest.main()
