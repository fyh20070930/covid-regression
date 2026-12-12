"""Reading and validating the course CSV files.

The 2022 edition of HW1 ships a 118-column training file:

* ``id``                          - row identifier (dropped),
* 37 state one-hot columns        - ``AL`` .. ``WA``,
* 5 days x 16 survey features     - ``cli`` .. ``tested_positive`` with the
  suffixes ``""``, ``.1``, ``.2``, ``.3``, ``.4``.

The label is the last column, ``tested_positive.4``. That is inferred from the
files themselves rather than from blog posts: the test file carries the same
state block and the same survey blocks but is missing *only* that one column,
which is exactly the quantity the competition asks to predict. ``check_layout``
turns that observation into an executable assertion.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ID_COLUMN = "id"
TARGET_COLUMN = "tested_positive.4"
N_STATE_COLUMNS = 37
N_DAYS = 5

#: The 16 survey features, identical for every day block.
SURVEY_FEATURES = (
    "cli",
    "ili",
    "hh_cmnty_cli",
    "nohh_cmnty_cli",
    "wearing_mask",
    "travel_outside_state",
    "work_outside_home",
    "shop",
    "restaurant",
    "spent_time",
    "large_event",
    "public_transit",
    "anxious",
    "depressed",
    "worried_finances",
    "tested_positive",
)

#: Feature matrix width: state one-hots plus five days of survey features,
#: minus the single label column (``tested_positive.4``) that becomes ``y``.
EXPECTED_N_FEATURES = N_STATE_COLUMNS + len(SURVEY_FEATURES) * N_DAYS - 1  # 116


class DatasetError(ValueError):
    """Raised when a CSV does not match the documented HW1 layout."""


class Dataset:
    """Immutable container for one split of the homework data."""

    __slots__ = ("ids", "features", "feature_names", "target")

    def __init__(
        self,
        ids: np.ndarray,
        features: np.ndarray,
        feature_names: tuple[str, ...],
        target: np.ndarray | None = None,
    ) -> None:
        features = np.asarray(features, dtype=np.float64)
        ids = np.asarray(ids)
        if features.ndim != 2:
            raise DatasetError(f"features must be 2-D, got shape {features.shape}")
        if features.shape[1] != len(feature_names):
            raise DatasetError("feature_names length does not match the feature matrix")
        if ids.shape[0] != features.shape[0]:
            raise DatasetError("ids and features disagree on the number of rows")
        if target is not None:
            target = np.asarray(target, dtype=np.float64)
            if target.shape != (features.shape[0],):
                raise DatasetError("target must be 1-D with one value per row")
            if not np.isfinite(target).all():
                raise DatasetError("target contains NaN or infinity")
            if target.min() < 0:
                raise DatasetError("target contains negative values")
        if not np.isfinite(features).all():
            raise DatasetError("features contain NaN or infinity")
        self.ids = ids
        self.features = features
        self.feature_names = tuple(feature_names)
        self.target = target

    @property
    def n_samples(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Dataset(n_samples={self.n_samples}, n_features={self.n_features}, "
            f"has_target={self.target is not None})"
        )


def _read_frame(path: str | pathlib.Path) -> pd.DataFrame:
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    frame = pd.read_csv(path)
    if ID_COLUMN not in frame.columns:
        raise DatasetError(f"{path.name} has no '{ID_COLUMN}' column")
    non_numeric = frame.drop(columns=[ID_COLUMN]).select_dtypes(exclude=[np.number])
    if not non_numeric.columns.empty:
        raise DatasetError(
            f"{path.name} has non-numeric columns: {list(non_numeric.columns)[:5]}"
        )
    return frame


def _split_columns(
    frame: pd.DataFrame, drop: list[str]
) -> tuple[np.ndarray, tuple[str, ...]]:
    columns = [c for c in frame.columns if c not in drop]
    return frame[columns].to_numpy(dtype=np.float64), tuple(columns)


def load_train(path: str | pathlib.Path, target_column: str = TARGET_COLUMN) -> Dataset:
    """Load ``covid.train.csv`` into features, ids and the regression target."""
    frame = _read_frame(path)
    if target_column not in frame.columns:
        raise DatasetError(f"training file has no target column '{target_column}'")
    features, names = _split_columns(frame, drop=[ID_COLUMN, target_column])
    target = frame[target_column].to_numpy(dtype=np.float64)
    dataset = Dataset(frame[ID_COLUMN].to_numpy(), features, names, target)
    check_layout(dataset)
    return dataset


def load_test(path: str | pathlib.Path) -> Dataset:
    """Load ``covid.test.csv`` (unlabelled) into features and ids."""
    frame = _read_frame(path)
    if TARGET_COLUMN in frame.columns:
        raise DatasetError(f"test file unexpectedly contains the target '{TARGET_COLUMN}'")
    features, names = _split_columns(frame, drop=[ID_COLUMN])
    dataset = Dataset(frame[ID_COLUMN].to_numpy(), features, names)
    check_layout(dataset)
    return dataset


def expected_feature_names() -> tuple[str, ...]:
    """Column order the loader must produce, derived from the layout constants."""
    states = tuple(n for n in _state_names())
    names: list[str] = list(states)
    for day in range(N_DAYS):
        for feature in SURVEY_FEATURES:
            column = feature if day == 0 else f"{feature}.{day}"
            if column != TARGET_COLUMN:
                names.append(column)
    return tuple(names)


def _state_names() -> tuple[str, ...]:
    return (
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "FL", "GA", "ID", "IL", "IN",
        "IA", "KS", "KY", "LA", "MD", "MA", "MI", "MN", "MS", "MO", "NE", "NV",
        "NJ", "NM", "NY", "NC", "OH", "OK", "OR", "RI", "SC", "TX", "UT", "VA",
        "WA",
    )


def check_layout(dataset: Dataset) -> None:
    """Assert the 37 states + 5 x 16 survey layout, minus the label column."""
    if dataset.n_features != EXPECTED_N_FEATURES:
        raise DatasetError(
            f"expected {EXPECTED_N_FEATURES} features, found {dataset.n_features}"
        )
    names = dataset.feature_names
    expected = expected_feature_names()
    if tuple(names) != expected:
        mismatch = next(
            (i, a, b) for i, (a, b) in enumerate(zip(names, expected)) if a != b
        ) if len(names) == len(expected) else None
        raise DatasetError(
            "feature columns do not match the documented HW1 layout"
            + (f" (first mismatch at index {mismatch[0]}: {mismatch[1]!r} != {mismatch[2]!r})" if mismatch else "")
        )
    if np.unique(dataset.ids).shape[0] != dataset.ids.shape[0]:
        raise DatasetError("ids are not unique")
