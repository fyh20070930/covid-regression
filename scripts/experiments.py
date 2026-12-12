"""Feature and target-transform experiments for HW1.

Each variant is scored with the same 5-fold split (seed 0) as the CLI, so the
numbers are directly comparable with ``python -m covid.cli sweep``.

Run with ``PYTHONPATH=src python scripts/experiments.py``.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.data import load_train  # noqa: E402
from covid.evaluate import cross_validate  # noqa: E402
from covid.features import StandardScaler  # noqa: E402
from covid.model import LinearRegression  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "covid.train_new.csv"


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def cv_rmse(X, y, alpha=1.0, top_k=None, log_target=False):
    """5-fold RMSE, optionally on log1p(target)."""
    transform = (lambda v: np.log1p(v)) if log_target else (lambda v: v)
    inverse = (lambda v: np.expm1(v)) if log_target else (lambda v: v)

    oof = np.full(y.shape, np.nan)
    for tr, va in __import__("covid.evaluate", fromlist=["kfold_indices"]).kfold_indices(len(y), 5, 0):
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
        if top_k is not None:
            from covid.features import CorrelationSelector

            sel = CorrelationSelector(top_k).fit(Xtr, transform(y[tr]))
            Xtr, Xva = sel.transform(Xtr), sel.transform(Xva)
        model = LinearRegression(l2=alpha).fit(Xtr, transform(y[tr]))
        oof[va] = inverse(model.predict(Xva))
    return rmse(y, oof)


def main() -> None:
    data = load_train(TRAIN)
    X, y, names = data.features, data.target, data.feature_names
    idx = {name: i for i, name in enumerate(names)}
    tp0, tp1, tp2, tp3 = (idx[f"tested_positive{s}"] for s in ("", ".1", ".2", ".3"))

    print(f"{'variant':<44}{'alpha':>7}{'top_k':>7}{'cv RMSE':>10}")
    rows = []

    def report(label, XX, alpha=1.0, top_k=None, log_target=False):
        score = cv_rmse(XX, y, alpha=alpha, top_k=top_k, log_target=log_target)
        print(f"{label:<44}{alpha:>7.2f}{str(top_k):>7}{score:>10.4f}")
        rows.append((label, score))

    report("raw 116 features", X, alpha=1.0, top_k=20)
    report("raw 116 features, log target", X, alpha=1.0, top_k=20, log_target=True)

    deltas = np.column_stack([X, X[:, tp3] - X[:, tp2], X[:, tp2] - X[:, tp1], X[:, tp1] - X[:, tp0]])
    report("raw + day-over-day deltas", deltas, alpha=1.0, top_k=20)
    report("raw + deltas, log target", deltas, alpha=1.0, top_k=20, log_target=True)

    logs = np.column_stack([X, np.log1p(X[:, tp3]), np.log1p(X[:, tp2])])
    report("raw + log(tp)", logs, alpha=1.0, top_k=20)

    quad = np.column_stack([X, X[:, tp3] ** 2, X[:, tp3] * X[:, idx["cli.3"]], X[:, tp3] * X[:, idx["ili.3"]]])
    report("raw + tp3 quadratic/interactions", quad, alpha=1.0, top_k=20)

    both = np.column_stack([deltas, np.log1p(X[:, tp3]), X[:, tp3] ** 2])
    report("deltas + log + quadratic", both, alpha=1.0, top_k=20)
    report("deltas + log + quadratic, log target", both, alpha=1.0, top_k=20, log_target=True)

    print("\nbest variant:", min(rows, key=lambda r: r[1]))


if __name__ == "__main__":
    main()
