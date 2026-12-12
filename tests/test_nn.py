"""Tests for the numpy MLP: analytic gradients, fitting, determinism, errors."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.nn import MLPRegressor  # noqa: E402


def numerical_gradient(model: MLPRegressor, X: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> list[np.ndarray]:
    """Finite-difference gradient of the loss wrt every weight matrix."""
    grads = []
    for W in model.weights_:
        grad = np.zeros_like(W)
        for index in np.ndindex(W.shape):
            original = W[index]
            W[index] = original + eps
            plus = model._loss(model._forward(X)[0][-1], y)
            W[index] = original - eps
            minus = model._loss(model._forward(X)[0][-1], y)
            W[index] = original
            grad[index] = (plus - minus) / (2 * eps)
        grads.append(grad)
    return grads


class GradientCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(6, 4))
        self.y = np.sin(self.X[:, 0]) + self.X[:, 1] - 0.3
        self.model = MLPRegressor(hidden=(5,), l2=1e-2)
        self.model._init_params(4, np.random.default_rng(1))
        self.model.y_mean_, self.model.y_std_ = 0.0, 1.0
        self.model.n_features_in_ = 4

    def test_analytic_weight_gradients_match_finite_differences(self) -> None:
        acts, pre = self.model._forward(self.X)
        analytic, _ = self.model._backward(acts, pre, self.y)
        numeric = numerical_gradient(self.model, self.X, self.y)
        for a, n in zip(analytic, numeric):
            self.assertTrue(np.allclose(a, n, atol=1e-7, rtol=1e-4), f"max diff {np.abs(a - n).max()}")

    def test_analytic_bias_gradients_match_finite_differences(self) -> None:
        acts, pre = self.model._forward(self.X)
        _, analytic_b = self.model._backward(acts, pre, self.y)
        eps = 1e-6
        for layer, b in enumerate(self.model.biases_):
            for index in range(b.shape[0]):
                original = b[index]
                b[index] = original + eps
                plus = self.model._loss(self.model._forward(self.X)[0][-1], self.y)
                b[index] = original - eps
                minus = self.model._loss(self.model._forward(self.X)[0][-1], self.y)
                b[index] = original
                self.assertAlmostEqual(analytic_b[layer][index], (plus - minus) / (2 * eps), places=5)


class FittingTests(unittest.TestCase):
    def test_learns_a_simple_linear_function(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.normal(size=(300, 3))
        y = 0.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] + 2.0
        model = MLPRegressor(hidden=(16,), lr=3e-3, epochs=400, seed=0).fit(X, y)
        pred = model.predict(X)
        self.assertLess(float(np.sqrt(np.mean((pred - y) ** 2))), 0.1)

    def test_history_is_recorded_and_decreasing(self) -> None:
        rng = np.random.default_rng(4)
        X = rng.normal(size=(200, 2))
        y = 2.0 * X[:, 0] - X[:, 1]
        model = MLPRegressor(hidden=(8,), epochs=120, lr=5e-3, seed=0).fit(X, y)
        history = model.history_["train_rmse"]
        self.assertGreater(len(history), 0)
        self.assertEqual(len(history), len(model.history_["val_rmse"]))
        self.assertLess(min(history), history[0])

    def test_explicit_validation_set_is_used(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.normal(size=(200, 2))
        y = X[:, 0] + 2 * X[:, 1]
        model = MLPRegressor(hidden=(8,), epochs=200, seed=0).fit(X[:150], y[:150], X[150:], y[150:])
        self.assertTrue(np.isfinite(model.predict(X[150:])).all())

    def test_same_seed_is_reproducible(self) -> None:
        rng = np.random.default_rng(6)
        X = rng.normal(size=(150, 3))
        y = X[:, 0] - X[:, 2]
        a = MLPRegressor(hidden=(8,), epochs=60, lr=5e-3, seed=42).fit(X, y).predict(X)
        b = MLPRegressor(hidden=(8,), epochs=60, lr=5e-3, seed=42).fit(X, y).predict(X)
        np.testing.assert_allclose(a, b)

    def test_different_seeds_differ(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(150, 3))
        y = X[:, 0] - X[:, 2]
        a = MLPRegressor(hidden=(8,), epochs=60, lr=5e-3, seed=1).fit(X, y).predict(X)
        b = MLPRegressor(hidden=(8,), epochs=60, lr=5e-3, seed=2).fit(X, y).predict(X)
        self.assertFalse(np.allclose(a, b))


class ErrorTests(unittest.TestCase):
    def test_predict_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            MLPRegressor().predict(np.zeros((2, 3)))

    def test_too_few_samples_raises(self) -> None:
        with self.assertRaises(ValueError):
            MLPRegressor().fit(np.zeros((4, 2)), np.zeros(4))

    def test_wrong_prediction_shape_raises(self) -> None:
        rng = np.random.default_rng(8)
        X = rng.normal(size=(60, 2))
        model = MLPRegressor(hidden=(4,), epochs=10).fit(X, X[:, 0])
        with self.assertRaises(ValueError):
            model.predict(np.zeros((3, 5)))

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            MLPRegressor(hidden=())
        with self.assertRaises(ValueError):
            MLPRegressor(val_fraction=0.9)
        with self.assertRaises(ValueError):
            MLPRegressor(l2=-1.0)

    def test_nan_input_raises(self) -> None:
        X = np.zeros((20, 2))
        y = np.zeros(20)
        X[0, 0] = np.nan
        with self.assertRaises(ValueError):
            MLPRegressor().fit(X, y)


if __name__ == "__main__":
    unittest.main()
