"""Small MLP hyper-parameter grid for HW1 (5-fold CV, seed 0).

Run with ``PYTHONPATH=src python scripts/tune_mlp.py``.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.data import load_train  # noqa: E402
from covid.evaluate import cross_validate  # noqa: E402
from covid.nn import MLPRegressor  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "covid.train_new.csv"

CONFIGS = [
    ("(64,32) lr3e-3 e600", dict(hidden=(64, 32), lr=3e-3, epochs=600, l2=1e-4, patience=60)),
    ("(128,64) lr1e-3 e1200", dict(hidden=(128, 64), lr=1e-3, epochs=1200, l2=1e-4, patience=100)),
    ("(64,) lr1e-3 e1500", dict(hidden=(64,), lr=1e-3, epochs=1500, l2=1e-3, patience=100)),
    ("(256,128) lr5e-4 e1500", dict(hidden=(256, 128), lr=5e-4, epochs=1500, l2=1e-3, patience=100)),
]


def main() -> None:
    data = load_train(TRAIN)
    for label, kwargs in CONFIGS:
        result = cross_validate(
            lambda: MLPRegressor(batch_size=64, seed=0, **kwargs),
            data.features,
            data.target,
            k=5,
            seed=0,
        )
        print(f"{label:<28} mean RMSE {result.mean_rmse:.4f} +/- {result.std_rmse:.4f}")


if __name__ == "__main__":
    main()
