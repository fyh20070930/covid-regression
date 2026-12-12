"""Tests for loading and validating the HW1 CSV files."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.data import (  # noqa: E402
    EXPECTED_N_FEATURES,
    TARGET_COLUMN,
    Dataset,
    DatasetError,
    check_layout,
    expected_feature_names,
    load_test,
    load_train,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "covid.train_new.csv"
TEST = ROOT / "data" / "raw" / "covid.test_un.csv"


def synthetic_frame(n_rows: int = 20, include_target: bool = True) -> pd.DataFrame:
    """Build a frame with the documented column layout but random values."""
    rng = np.random.default_rng(0)
    names = list(expected_feature_names())
    if include_target:
        names.append(TARGET_COLUMN)
    data = {name: rng.normal(size=n_rows) for name in names}
    if include_target:
        data[TARGET_COLUMN] = rng.uniform(0.5, 20.0, size=n_rows)
    frame = pd.DataFrame(data)
    frame.insert(0, "id", np.arange(n_rows))
    return frame


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = load_train(TRAIN)
        cls.test = load_test(TEST)

    def test_train_shape(self) -> None:
        self.assertEqual(self.train.n_samples, 2699)
        self.assertEqual(self.train.n_features, EXPECTED_N_FEATURES)
        self.assertEqual(EXPECTED_N_FEATURES, 116)

    def test_test_shape(self) -> None:
        self.assertEqual(self.test.n_samples, 1078)
        self.assertEqual(self.test.n_features, EXPECTED_N_FEATURES)
        self.assertIsNone(self.test.target)

    def test_target_is_the_last_training_column(self) -> None:
        frame = pd.read_csv(TRAIN)
        self.assertEqual(frame.columns[-1], TARGET_COLUMN)
        self.assertNotIn(TARGET_COLUMN, self.test.feature_names)

    def test_target_values_are_positive_rates(self) -> None:
        target = self.train.target
        self.assertGreater(target.min(), 0.0)
        self.assertLess(target.max(), 100.0)
        self.assertAlmostEqual(float(target.mean()), 9.8193, places=3)

    def test_feature_names_are_unique(self) -> None:
        self.assertEqual(len(set(self.train.feature_names)), len(self.train.feature_names))

    def test_state_one_hots_sum_to_one(self) -> None:
        state_block = self.train.features[:, :37]
        np.testing.assert_allclose(state_block.sum(axis=1), 1.0, atol=1e-9)

    def test_ids_are_unique_and_ordered(self) -> None:
        for dataset in (self.train, self.test):
            self.assertEqual(len(set(dataset.ids)), dataset.n_samples)
        np.testing.assert_array_equal(self.test.ids, np.arange(len(self.test.ids)))

    def test_no_missing_values(self) -> None:
        self.assertTrue(np.isfinite(self.train.features).all())
        self.assertTrue(np.isfinite(self.test.features).all())


class LoaderErrorTests(unittest.TestCase):
    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_train(ROOT / "data" / "raw" / "does-not-exist.csv")

    def test_wrong_target_column_raises(self) -> None:
        with self.assertRaises(DatasetError):
            load_train(TRAIN, target_column="tested_positive.2")

    def test_test_file_with_target_raises(self) -> None:
        with self.assertRaises(DatasetError):
            load_test(TRAIN)

    def test_non_numeric_column_raises(self) -> None:
        frame = synthetic_frame()
        frame["broken"] = "text"
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "broken.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(DatasetError):
                load_train(path)

    def test_wrong_column_count_raises(self) -> None:
        frame = synthetic_frame().drop(columns=["cli.2"])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "short.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(DatasetError):
                load_train(path)

    def test_dataframe_roundtrip_matches_layout(self) -> None:
        frame = synthetic_frame(30)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "train.csv"
            frame.to_csv(path, index=False)
            dataset = load_train(path)
        self.assertEqual(dataset.n_samples, 30)
        self.assertEqual(dataset.feature_names, expected_feature_names())


class DatasetValidationTests(unittest.TestCase):
    def test_rejects_nan_features(self) -> None:
        features = np.zeros((4, EXPECTED_N_FEATURES))
        features[1, 3] = np.nan
        with self.assertRaises(DatasetError):
            Dataset(np.arange(4), features, expected_feature_names(), np.ones(4))

    def test_rejects_negative_target(self) -> None:
        features = np.zeros((4, EXPECTED_N_FEATURES))
        target = np.array([1.0, -1.0, 2.0, 3.0])
        with self.assertRaises(DatasetError):
            Dataset(np.arange(4), features, expected_feature_names(), target)

    def test_rejects_target_of_wrong_length(self) -> None:
        features = np.zeros((4, EXPECTED_N_FEATURES))
        with self.assertRaises(DatasetError):
            Dataset(np.arange(4), features, expected_feature_names(), np.ones(3))

    def test_rejects_one_dimensional_features(self) -> None:
        with self.assertRaises(DatasetError):
            Dataset(np.arange(4), np.zeros(EXPECTED_N_FEATURES), expected_feature_names())

    def test_rejects_duplicate_ids(self) -> None:
        features = np.zeros((3, EXPECTED_N_FEATURES))
        dataset = Dataset(np.array([1, 1, 2]), features, expected_feature_names())
        with self.assertRaises(DatasetError):
            check_layout(dataset)

    def test_expected_feature_names_order(self) -> None:
        names = expected_feature_names()
        self.assertEqual(len(names), EXPECTED_N_FEATURES)
        self.assertEqual(names[0], "AL")
        self.assertEqual(names[36], "WA")
        self.assertEqual(names[37], "cli")
        self.assertNotIn(TARGET_COLUMN, names)


if __name__ == "__main__":
    unittest.main()
