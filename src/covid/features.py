"""Feature preprocessing implemented with numpy only."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance scaling that never leaks validation statistics.

    ``fit`` must only ever see training rows; ``transform`` is then applied to
    validation and test rows with the training statistics.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _check_matrix(self, X: np.ndarray, *, name: str) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError(f"{name} contains NaN or infinity")
        return X

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = self._check_matrix(X, name="X")
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # a constant column carries no information; dividing by ~0 would explode
        std = np.where(std < 1e-12, 1.0, std)
        self.scale_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler is not fitted yet")
        X = self._check_matrix(X, name="X")
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"expected {self.mean_.shape[0]} features, got {X.shape[1]}"
            )
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler is not fitted yet")
        X = self._check_matrix(X, name="X")
        return X * self.scale_ + self.mean_


class CorrelationSelector:
    """Keep the ``k`` features whose absolute Pearson correlation is highest."""

    def __init__(self, k: int) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        self.k = k
        self.indices_: np.ndarray | None = None
        self.scores_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CorrelationSelector":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X and y have incompatible shapes")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X or y contains NaN or infinity")
        x_center = X - X.mean(axis=0)
        y_center = y - y.mean()
        x_norm = np.sqrt((x_center**2).sum(axis=0))
        y_norm = np.sqrt((y_center**2).sum())
        if y_norm < 1e-12:
            raise ValueError("y is constant; correlation is undefined")
        safe_norm = np.where(x_norm < 1e-12, np.inf, x_norm)
        corr = (x_center * y_center[:, None]).sum(axis=0) / (safe_norm * y_norm)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        k = min(self.k, X.shape[1])
        self.indices_ = np.argsort(-np.abs(corr), kind="stable")[:k]
        self.scores_ = corr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.indices_ is None:
            raise RuntimeError("CorrelationSelector is not fitted yet")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        return X[:, self.indices_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def get_support(self) -> np.ndarray:
        if self.indices_ is None:
            raise RuntimeError("CorrelationSelector is not fitted yet")
        support = np.zeros(self.scores_.shape[0], dtype=bool)
        support[self.indices_] = True
        return support

    def selected_names(self, names: tuple[str, ...] | list[str]) -> list[str]:
        if self.indices_ is None:
            raise RuntimeError("CorrelationSelector is not fitted yet")
        return [names[i] for i in self.indices_]
