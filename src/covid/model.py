"""Two from-scratch linear regressors: closed form and gradient descent.

Both minimise ``0.5 * mean((y - Xw - b)^2) + 0.5 * l2 * ||w||^2`` and never
penalise the intercept. The closed-form solver is used for the reported model;
the gradient-descent solver exists so the homework's "train a model with
gradient descent" idea is covered too, and so the two can be cross-checked in
the unit tests.
"""

from __future__ import annotations

import numpy as np


class _LinearModelBase:
    """Shared shape handling and prediction for the two solvers."""

    def __init__(self, l2: float = 0.0, fit_intercept: bool = True) -> None:
        if l2 < 0:
            raise ValueError(f"l2 must be >= 0, got {l2!r}")
        self.l2 = float(l2)
        self.fit_intercept = bool(fit_intercept)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int | None = None

    def _check_fit_input(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        if X.shape[0] < 2:
            raise ValueError("at least two samples are required")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X or y contains NaN or infinity")
        return X, y

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("model is not fitted yet")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"expected {self.coef_.shape[0]} features, got {X.shape[1]}"
            )
        return X @ self.coef_ + self.intercept_


class LinearRegression(_LinearModelBase):
    """Ridge regression solved through the normal equations."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X, y = self._check_fit_input(X, y)
        self.n_features_in_ = X.shape[1]
        if self.fit_intercept:
            x_mean = X.mean(axis=0)
            y_mean = float(y.mean())
            Xc = X - x_mean
            yc = y - y_mean
        else:
            x_mean = np.zeros(X.shape[1])
            y_mean = 0.0
            Xc, yc = X, y

        gram = Xc.T @ Xc
        if self.l2 > 0:
            gram = gram + self.l2 * np.eye(gram.shape[0])
        rhs = Xc.T @ yc
        try:
            coef = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:  # pragma: no cover - only for singular grams
            coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        if not np.isfinite(coef).all():  # pragma: no cover - defensive
            raise ValueError("solver produced non-finite coefficients")

        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef) if self.fit_intercept else 0.0
        return self


class GradientDescentRegressor(_LinearModelBase):
    """Full-batch gradient descent on mean squared error.

    Features should be standardised before fitting, otherwise the fixed
    learning rate is unusable; the regression tests check convergence to the
    closed-form solution on standardised toy data.
    """

    def __init__(
        self,
        l2: float = 0.0,
        lr: float = 0.1,
        epochs: int = 3000,
        tol: float = 1e-10,
        fit_intercept: bool = True,
    ) -> None:
        super().__init__(l2=l2, fit_intercept=fit_intercept)
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr!r}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs!r}")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.tol = float(tol)
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientDescentRegressor":
        X, y = self._check_fit_input(X, y)
        n, d = X.shape
        self.n_features_in_ = d
        coef = np.zeros(d)
        intercept = float(y.mean()) if self.fit_intercept else 0.0
        self.loss_history_ = []

        for epoch in range(self.epochs):
            residual = X @ coef + intercept - y
            loss = 0.5 * float(np.mean(residual**2)) + 0.5 * self.l2 * float(coef @ coef)
            self.loss_history_.append(loss)

            grad_coef = X.T @ residual / n + self.l2 * coef
            coef = coef - self.lr * grad_coef
            if self.fit_intercept:
                intercept = intercept - self.lr * float(residual.mean())
            self.n_iter_ = epoch + 1
            if float(np.max(np.abs(grad_coef))) < self.tol:
                break

        self.coef_ = coef
        self.intercept_ = intercept
        return self
