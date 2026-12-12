"""End-to-end tests: CLI training on synthetic data, submission format, holdout skill."""

from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from covid.cli import main  # noqa: E402
from covid.data import (  # noqa: E402
    TARGET_COLUMN,
    expected_feature_names,
    load_test,
    load_train,
)
from covid.evaluate import train_valid_split  # noqa: E402
from covid.features import StandardScaler  # noqa: E402
from covid.metrics import rmse  # noqa: E402
from covid.model import LinearRegression  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "raw" / "covid.train_new.csv"
TEST = ROOT / "data" / "raw" / "covid.test_un.csv"


def write_synthetic_dataset(directory: pathlib.Path, n_rows: int = 40) -> tuple[pathlib.Path, pathlib.Path]:
    """Write a small train/test pair with the exact HW1 column layout."""
    rng = np.random.default_rng(0)
    names = list(expected_feature_names())
    train = {name: rng.normal(size=n_rows) for name in names}
    train[TARGET_COLUMN] = np.abs(rng.normal(loc=10.0, scale=3.0, size=n_rows))
    train_frame = pd.DataFrame(train)
    train_frame.insert(0, "id", np.arange(n_rows))
    train_path = directory / "train.csv"
    train_frame.to_csv(train_path, index=False)

    test_names = names  # the 116 feature columns, without the label column
    test = {name: rng.normal(size=8) for name in test_names}
    test_frame = pd.DataFrame(test)
    test_frame.insert(0, "id", np.arange(8))
    test_path = directory / "test.csv"
    test_frame.to_csv(test_path, index=False)
    return train_path, test_path


class CliTests(unittest.TestCase):
    def test_train_writes_submission_and_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            train_path, test_path = write_synthetic_dataset(tmp_path)
            submission = tmp_path / "submission.csv"
            report = tmp_path / "reports" / "model_card.json"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = main(
                    [
                        "--train", str(train_path),
                        "--test", str(test_path),
                        "train",
                        "--model", "closed_form",
                        "--k", "3",
                        "--submission", str(submission),
                        "--report", str(report),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(submission.exists())
            self.assertTrue(report.exists())
            frame = pd.read_csv(submission)
            self.assertEqual(list(frame.columns), ["id", "value"])
            self.assertEqual(len(frame), 8)
            self.assertTrue(np.isfinite(frame["value"]).all())
            self.assertTrue((frame["value"] >= 0).all())

    def test_verify_accepts_a_valid_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            train_path, test_path = write_synthetic_dataset(tmp_path)
            submission = tmp_path / "submission.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [
                        "--train", str(train_path),
                        "--test", str(test_path),
                        "train",
                        "--model", "closed_form",
                        "--k", "3",
                        "--submission", str(submission),
                        "--report", str(tmp_path / "card.json"),
                    ]
                )
                code = main(
                    [
                        "--test", str(test_path),
                        "verify",
                        "--submission", str(submission),
                    ]
                )
            self.assertEqual(code, 0)

    def test_verify_rejects_wrong_row_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            _, test_path = write_synthetic_dataset(tmp_path)
            bad = tmp_path / "bad.csv"
            pd.DataFrame({"id": [0, 1], "value": [1.0, 2.0]}).to_csv(bad, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["--test", str(test_path), "verify", "--submission", str(bad)])
            self.assertEqual(code, 1)

    def test_verify_rejects_negative_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            _, test_path = write_synthetic_dataset(tmp_path)
            test_frame = pd.read_csv(test_path)
            bad = tmp_path / "bad.csv"
            pd.DataFrame({"id": test_frame["id"], "value": np.full(len(test_frame), -1.0)}).to_csv(
                bad, index=False
            )
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["--test", str(test_path), "verify", "--submission", str(bad)])
            self.assertEqual(code, 1)


class RealDataSkillTests(unittest.TestCase):
    """The reproduction must actually learn something on the real files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train = load_train(TRAIN)
        cls.test = load_test(TEST)

    def test_holdout_rmse_beats_the_constant_baseline(self) -> None:
        X, y = self.train.features, self.train.target
        train_idx, valid_idx = train_valid_split(len(y), valid_ratio=0.2, seed=0)
        scaler = StandardScaler().fit(X[train_idx])
        model = LinearRegression(l2=1.0).fit(scaler.transform(X[train_idx]), y[train_idx])
        pred = model.predict(scaler.transform(X[valid_idx]))
        model_rmse = rmse(y[valid_idx], pred)
        baseline_rmse = rmse(y[valid_idx], np.full(len(valid_idx), y[train_idx].mean()))
        self.assertLess(model_rmse, baseline_rmse / 3.0)
        self.assertLess(model_rmse, 2.0)

    def test_predictions_on_the_test_file_are_finite(self) -> None:
        X, y = self.train.features, self.train.target
        scaler = StandardScaler().fit(X)
        model = LinearRegression(l2=1.0).fit(scaler.transform(X), y)
        pred = model.predict(scaler.transform(self.test.features))
        self.assertEqual(pred.shape, (self.test.n_samples,))
        self.assertTrue(np.isfinite(pred).all())

    def test_committed_submission_if_present_is_valid(self) -> None:
        submission = ROOT / "submission.csv"
        if not submission.exists():
            self.skipTest("submission.csv has not been generated yet")
        frame = pd.read_csv(submission)
        self.assertEqual(len(frame), self.test.n_samples)
        np.testing.assert_array_equal(frame["id"].to_numpy(), self.test.ids)
        self.assertTrue((frame["value"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
