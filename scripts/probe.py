"""Schema probe for the ML2022 HW1 files actually on disk.

The 2022 edition of HW1 regresses `tested_positive.2` (COVID-19 positive tests)
instead of the 2020 PM2.5 target, so the layout has to be verified rather than
assumed. Prints block sizes, target statistics and a mean-baseline RMSE.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FEATURE_NAMES = [
    "cli", "ili", "hh_cmnty_cli", "nohh_cmnty_cli", "wearing_mask",
    "travel_outside_state", "work_outside_home", "shop", "restaurant",
    "spent_time", "large_event", "public_transit", "anxious", "depressed",
    "worried_finances", "tested_positive",
]


def main() -> None:
    train = pd.read_csv(RAW / "covid.train_new.csv")
    test = pd.read_csv(RAW / "covid.test_un.csv")
    print("train:", train.shape, "test:", test.shape)

    state_cols = [c for c in train.columns if c.isupper() and len(c) == 2]
    print("state one-hot columns:", len(state_cols))
    print("sum per state column (should be 1):", train[state_cols].sum(axis=1).unique())

    day_cols = [c for c in train.columns if "." in c]
    blocks = {}
    for c in day_cols:
        blocks.setdefault(c.rsplit(".", 1)[-1], []).append(c)
    for suffix, cols in sorted(blocks.items()):
        print(f"block .{suffix}: {len(cols)} columns")
    print("first block columns:", [c for c in train.columns if "." not in c and c not in state_cols and c != "id"])
    print("has target tested_positive.2 in train:", "tested_positive.2" in train.columns)
    print("has target tested_positive.2 in test:", "tested_positive.2" in test.columns)
    print("test columns missing vs train:", sorted(set(train.columns) - set(test.columns)))

    target = train["tested_positive.2"]
    print("\ntarget stats: mean=%.4f std=%.4f min=%.4f max=%.4f" % (
        target.mean(), target.std(), target.min(), target.max()))

    y = target.to_numpy(dtype=float)
    mean_pred = np.full_like(y, y.mean())
    rmse_mean = float(np.sqrt(np.mean((y - mean_pred) ** 2)))
    print("RMSE of predicting the training mean: %.4f" % rmse_mean)

    # how much does the previous day's same quantity help?
    prev = train["tested_positive.1"].to_numpy(dtype=float)
    print("RMSE of copying tested_positive.1: %.4f" % float(np.sqrt(np.mean((y - prev) ** 2))))
    print("corr(tested_positive.1, tested_positive.2) = %.4f" % np.corrcoef(prev, y)[0, 1])

    print("\nnumeric dtype count:", train.select_dtypes(include=[np.number]).shape[1])
    print("any NaN:", bool(train.isna().any().any() or test.isna().any().any()))


if __name__ == "__main__":
    main()
