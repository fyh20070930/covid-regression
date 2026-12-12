"""Splitting and cross-validation helpers.

Every fold re-fits the scaler on its own training part, so no validation
statistic leaks into training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .features import CorrelationSelector, StandardScaler
from .metrics import rmse


class _Model(Protocol):  # pragma: no cover - structural typing only
    def fit(self, X: np.ndarray, y: np.ndarray) -> object: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


ModelFactory = Callable[[], _Model]


@dataclass(frozen=True)
class CVResult:
    fold_rmse: tuple[float, ...]
    oof_predictions: np.ndarray

    @property
    def mean_rmse(self) -> float:
        return float(np.mean(self.fold_rmse))

    @property
    def std_rmse(self) -> float:
        return float(np.std(self.fold_rmse))

    def as_dict(self) -> dict[str, object]:
        return {
            "fold_rmse": [round(v, 6) for v in self.fold_rmse],
            "mean_rmse": round(self.mean_rmse, 6),
            "std_rmse": round(self.std_rmse, 6),
        }


def train_valid_split(
    n_samples: int, valid_ratio: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Random train/validation index split with no overlap."""
    if n_samples < 2:
        raise ValueError("need at least two samples")
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError(f"valid_ratio must be in (0, 1), got {valid_ratio!r}")
    n_valid = int(round(n_samples * valid_ratio))
    n_valid = min(max(n_valid, 1), n_samples - 1)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_samples)
    return order[n_valid:], order[:n_valid]


def kfold_indices(n_samples: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``k`` (train_idx, valid_idx) pairs covering every row once."""
    if n_samples < 2:
        raise ValueError("need at least two samples")
    if not 2 <= k <= n_samples:
        raise ValueError(f"k must be between 2 and {n_samples}, got {k!r}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_samples)
    folds = np.array_split(order, k)
    pairs = []
    for i in range(k):
        valid = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        pairs.append((train, valid))
    return pairs


def cross_validate(
    model_factory: ModelFactory,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    seed: int = 0,
    top_k: int | None = None,
    standardize: bool = True,
) -> CVResult:
    """K-fold RMSE with per-fold scaling and optional feature selection."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X and y have incompatible shapes")

    oof = np.full(y.shape, np.nan, dtype=np.float64)
    scores: list[float] = []
    for train_idx, valid_idx in kfold_indices(X.shape[0], k=k, seed=seed):
        X_tr, X_va = X[train_idx], X[valid_idx]
        y_tr, y_va = y[train_idx], y[valid_idx]
        if standardize:
            scaler = StandardScaler().fit(X_tr)
            X_tr, X_va = scaler.transform(X_tr), scaler.transform(X_va)
        if top_k is not None:
            selector = CorrelationSelector(top_k).fit(X_tr, y_tr)
            X_tr, X_va = selector.transform(X_tr), selector.transform(X_va)
        model = model_factory()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        oof[valid_idx] = pred
        scores.append(rmse(y_va, pred))
    return CVResult(fold_rmse=tuple(scores), oof_predictions=oof)
