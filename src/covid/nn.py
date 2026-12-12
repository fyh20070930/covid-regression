"""A small multi-layer perceptron written with numpy only.

The homework asks for a deep-neural-network solution, but the machine used for
this reproduction has no GPU and no torch, so the network, its backpropagation
and the Adam optimiser are implemented directly. Dimensions are tiny
(116 -> 64 -> 32 -> 1, about 9.5k parameters) and training takes a few seconds.

Design notes
------------
* Inputs are expected to be standardised by the caller; the target is
  standardised internally so the learning rate is scale-free.
* ``fit`` holds out ``val_fraction`` of the rows for early stopping unless an
  explicit validation set is given, and restores the best weights afterwards.
* Everything is seeded with ``numpy.random.default_rng`` for reproducibility.
"""

from __future__ import annotations

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class MLPRegressor:
    """Fully connected regression network trained with Adam and early stopping."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 32),
        lr: float = 3e-3,
        epochs: int = 400,
        batch_size: int = 64,
        l2: float = 1e-4,
        patience: int = 30,
        seed: int = 0,
        val_fraction: float = 0.15,
    ) -> None:
        if not hidden or any(h < 1 for h in hidden):
            raise ValueError(f"hidden must be positive layer sizes, got {hidden!r}")
        if lr <= 0 or epochs < 1 or batch_size < 1:
            raise ValueError("lr, epochs and batch_size must be positive")
        if l2 < 0:
            raise ValueError("l2 must be >= 0")
        if not 0.0 <= val_fraction < 0.5:
            raise ValueError("val_fraction must be in [0, 0.5)")
        self.hidden = tuple(int(h) for h in hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.patience = int(patience)
        self.seed = int(seed)
        self.val_fraction = float(val_fraction)

        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.n_features_in_: int | None = None
        self.best_epoch_: int = 0
        self.history_: dict[str, list[float]] = {"train_rmse": [], "val_rmse": []}

    # ------------------------------------------------------------------ maths
    def _init_params(self, n_features: int, rng: np.random.Generator) -> None:
        sizes = (n_features, *self.hidden, 1)
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation for the ReLU layers
            self.weights_.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
            self.biases_.append(np.zeros(fan_out))

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations = []
        current = X
        n_layers = len(self.weights_)
        for i, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = current @ W + b
            pre_activations.append(z)
            current = z if i == n_layers - 1 else _relu(z)
            activations.append(current)
        return activations, pre_activations

    def _loss(self, pred: np.ndarray, y: np.ndarray) -> float:
        y_col = y.reshape(-1, 1)
        mse = 0.5 * float(np.mean((pred - y_col) ** 2))
        reg = 0.5 * self.l2 * sum(float(np.sum(W**2)) for W in self.weights_)
        return mse + reg

    def _backward(
        self, activations: list[np.ndarray], pre_activations: list[np.ndarray], y: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        n = y.shape[0]
        n_layers = len(self.weights_)
        grad_w = [np.zeros_like(W) for W in self.weights_]
        grad_b = [np.zeros_like(b) for b in self.biases_]

        y_col = y.reshape(-1, 1)
        if activations[-1].shape != y_col.shape:
            raise ValueError(
                f"output shape {activations[-1].shape} does not match target {y_col.shape}"
            )
        delta = (activations[-1] - y_col) / n  # dL/dz of the output layer
        for layer in reversed(range(n_layers)):
            grad_w[layer] = activations[layer].T @ delta + self.l2 * self.weights_[layer]
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.weights_[layer].T) * (pre_activations[layer - 1] > 0)
        return grad_w, grad_b

    # ------------------------------------------------------------------- API
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "MLPRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X and y have incompatible shapes")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X or y contains NaN or infinity")
        if X.shape[0] < 8:
            raise ValueError("at least eight samples are required")

        rng = np.random.default_rng(self.seed)
        self.n_features_in_ = X.shape[1]

        if X_val is None and self.val_fraction > 0:
            n_val = max(int(round(X.shape[0] * self.val_fraction)), 1)
            order = rng.permutation(X.shape[0])
            val_idx, tr_idx = order[:n_val], order[n_val:]
            X_train, y_train = X[tr_idx], y[tr_idx]
            X_val, y_val = X[val_idx], y[val_idx]
        else:
            X_train, y_train = X, y

        self.y_mean_ = float(y_train.mean())
        self.y_std_ = float(y_train.std()) or 1.0
        y_train_scaled = (y_train - self.y_mean_) / self.y_std_
        val_scaled = None if X_val is None else (y_val - self.y_mean_) / self.y_std_

        self._init_params(X.shape[1], rng)
        m_w = [np.zeros_like(W) for W in self.weights_]
        v_w = [np.zeros_like(W) for W in self.weights_]
        m_b = [np.zeros_like(b) for b in self.biases_]
        v_b = [np.zeros_like(b) for b in self.biases_]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        best_val = float("inf")
        best_state: tuple[list[np.ndarray], list[np.ndarray]] | None = None
        stale = 0
        self.history_ = {"train_rmse": [], "val_rmse": []}

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(X_train.shape[0])
            for start in range(0, X_train.shape[0], self.batch_size):
                batch = order[start : start + self.batch_size]
                xb, yb = X_train[batch], y_train_scaled[batch]
                acts, pre = self._forward(xb)
                grad_w, grad_b = self._backward(acts, pre, yb)

                step = epoch - 1 + start / max(X_train.shape[0], 1)
                bias_correction1 = 1.0 - beta1 ** (epoch)
                bias_correction2 = 1.0 - beta2 ** (epoch)
                for i in range(len(self.weights_)):
                    m_w[i] = beta1 * m_w[i] + (1 - beta1) * grad_w[i]
                    v_w[i] = beta2 * v_w[i] + (1 - beta2) * grad_w[i] ** 2
                    m_b[i] = beta1 * m_b[i] + (1 - beta1) * grad_b[i]
                    v_b[i] = beta2 * v_b[i] + (1 - beta2) * grad_b[i] ** 2
                    self.weights_[i] -= self.lr * (m_w[i] / bias_correction1) / (
                        np.sqrt(v_w[i] / bias_correction2) + eps
                    )
                    self.biases_[i] -= self.lr * (m_b[i] / bias_correction1) / (
                        np.sqrt(v_b[i] / bias_correction2) + eps
                    )
                del step

            train_pred = self._forward(X_train)[0][-1].reshape(-1)
            train_rmse = float(np.sqrt(np.mean((train_pred - y_train_scaled) ** 2)))
            self.history_["train_rmse"].append(train_rmse)

            if X_val is not None:
                val_pred = self._forward(X_val)[0][-1].reshape(-1)
                val_rmse = float(np.sqrt(np.mean((val_pred - val_scaled) ** 2)))
            else:
                val_rmse = train_rmse
            self.history_["val_rmse"].append(val_rmse)

            if val_rmse < best_val - 1e-4:
                best_val = val_rmse
                self.best_epoch_ = epoch
                best_state = ([W.copy() for W in self.weights_], [b.copy() for b in self.biases_])
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            self.weights_, self.biases_ = best_state
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.weights_:
            raise RuntimeError("MLPRegressor is not fitted yet")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong shape for this model")
        scaled = self._forward(X)[0][-1].reshape(-1)
        return scaled * self.y_std_ + self.y_mean_
