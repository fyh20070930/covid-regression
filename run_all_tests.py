"""One command to run every check and regenerate docs/05_test_report.md.

Usage (from the repository root)::

    python run_all_tests.py            # unit tests + data checks + linear gate
    python run_all_tests.py --full     # additionally refit the MLP with 5-fold CV

Exit code is 0 only if every check passes. The Markdown report is written from
the captured output, so it always reflects a real run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from covid.data import TARGET_COLUMN, load_test, load_train  # noqa: E402
from covid.evaluate import cross_validate  # noqa: E402
from covid.metrics import r2_score_value, rmse  # noqa: E402
from covid.model import LinearRegression  # noqa: E402
from covid.nn import MLPRegressor  # noqa: E402

TRAIN_PATH = ROOT / "data" / "raw" / "covid.train_new.csv"
TEST_PATH = ROOT / "data" / "raw" / "covid.test_un.csv"
SUBMISSION = ROOT / "submission.csv"
REPORT = ROOT / "docs" / "05_test_report.md"


def run_unittest_suite() -> tuple[bool, str, int, int]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    ok = result.wasSuccessful()
    return ok, stream.getvalue(), result.testsRun, len(result.failures) + len(result.errors)


def check_data() -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    train = load_train(TRAIN_PATH)
    test = load_test(TEST_PATH)

    checks.append(("训练集形状", train.n_samples == 2699 and train.n_features == 116,
                   f"{train.n_samples} 行 x {train.n_features} 列"))
    checks.append(("测试集形状", test.n_samples == 1078 and test.n_features == 116,
                   f"{test.n_samples} 行 x {test.n_features} 列"))
    checks.append(("目标列", TARGET_COLUMN == "tested_positive.4",
                   f"target = {TARGET_COLUMN}"))
    checks.append(("无缺失值", bool(np.isfinite(train.features).all() and np.isfinite(test.features).all()),
                   "训练/测试均无 NaN 或 inf"))
    checks.append(("id 唯一", len(set(train.ids)) == train.n_samples and len(set(test.ids)) == test.n_samples,
                   "训练集与测试集 id 均唯一"))
    target = train.target
    checks.append(("目标为正值", bool(target.min() > 0), f"min={target.min():.4f} max={target.max():.4f}"))
    return checks


def check_baselines() -> list[tuple[str, bool, str]]:
    train = load_train(TRAIN_PATH)
    y = train.target
    constant = rmse(y, np.full_like(y, y.mean()))
    previous = train.features[:, train.feature_names.index("tested_positive.3")]
    yesterday = rmse(y, previous)
    result = cross_validate(
        lambda: LinearRegression(l2=1.0), train.features, y, k=5, seed=0, top_k=20
    )
    linear_ok = result.mean_rmse < yesterday * 0.99 and result.mean_rmse < 1.2
    return [
        ("常数基线（预测均值）RMSE", constant > 0, f"{constant:.4f}"),
        ("复制昨日基线 RMSE", yesterday > 0, f"{yesterday:.4f}"),
        ("线性回归（α=1, top-20 特征）5 折 RMSE", linear_ok,
         f"{result.mean_rmse:.4f} +/- {result.std_rmse:.4f}"),
    ]


def check_full_model() -> list[tuple[str, bool, str]]:
    train = load_train(TRAIN_PATH)
    y = train.target
    previous = train.features[:, train.feature_names.index("tested_positive.3")]
    yesterday = rmse(y, previous)
    result = cross_validate(
        lambda: MLPRegressor(hidden=(256, 128), lr=5e-4, epochs=1500, batch_size=64,
                             l2=1e-3, patience=100, seed=0),
        train.features,
        y,
        k=5,
        seed=0,
    )
    r2 = r2_score_value(y, result.oof_predictions)
    return [
        ("MLP 5 折 RMSE", result.mean_rmse < yesterday, f"{result.mean_rmse:.4f} +/- {result.std_rmse:.4f}"),
        ("MLP 优于线性模型", result.mean_rmse < 1.0534, f"{result.mean_rmse:.4f} < 1.0534"),
        ("MLP 折外预测 R^2", r2 > 0.95, f"{r2:.4f}"),
        ("各折 RMSE", True, ", ".join(f"{v:.4f}" for v in result.fold_rmse)),
    ]


def check_submission() -> list[tuple[str, bool, str]]:
    if not SUBMISSION.exists():
        return [("submission.csv 存在", False, "文件缺失，请先运行 train 命令")]
    test = load_test(TEST_PATH)
    frame = pd.read_csv(SUBMISSION)
    ids_ok = frame["id"].equals(pd.Series(test.ids))
    values_ok = bool(np.isfinite(frame["value"]).all() and (frame["value"] >= 0).all())
    return [
        ("submission 行数", len(frame) == test.n_samples, f"{len(frame)} 行（期望 {test.n_samples}）"),
        ("submission 列名", list(frame.columns) == ["id", "value"], str(list(frame.columns))),
        ("submission id 对齐", bool(ids_ok), "与 test.csv 顺序一致"),
        ("submission 数值有效", values_ok,
         f"范围 [{frame['value'].min():.4f}, {frame['value'].max():.4f}]，均值 {frame['value'].mean():.4f}"),
    ]


def write_report(ok: bool, unittest_output: str, n_tests: int, n_bad: int,
                 sections: dict[str, list[tuple[str, bool, str]]], full: bool) -> None:
    lines = [
        "# 测试报告（自动生成）",
        "",
        f"- 生成时间：{dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 运行模式：{'全量（含 MLP 5 折重训）' if full else '快速（单元测试 + 基线 + 提交校验）'}",
        f"- 结论：**{'全部通过' if ok else '存在失败项'}**",
        f"- unittest：{n_tests} 个测试，失败/错误 {n_bad} 个",
        "",
    ]
    for title, checks in sections.items():
        lines += [f"## {title}", "", "| 检查项 | 结果 | 明细 |", "| --- | :---: | --- |"]
        for name, passed, detail in checks:
            lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} | {detail} |")
        lines.append("")
    lines += ["## unittest 原始输出", "", "```text", unittest_output.strip(), "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="additionally refit the MLP with 5-fold CV")
    args = parser.parse_args()

    print("== unittest ==")
    tests_ok, output, n_tests, n_bad = run_unittest_suite()
    print(output)
    print(f"unittest: {n_tests} tests, {n_bad} problems")

    sections = {
        "数据完整性": check_data(),
        "基线与线性模型": check_baselines(),
        "提交文件": check_submission(),
    }
    if args.full:
        print("== MLP 5-fold CV (this takes a few minutes) ==")
        sections["MLP 模型（全量）"] = check_full_model()

    all_ok = tests_ok and all(passed for checks in sections.values() for _, passed, _ in checks)
    write_report(all_ok, output, n_tests, n_bad, sections, args.full)

    print("\n== summary ==")
    for title, checks in sections.items():
        for name, passed, detail in checks:
            print(f"[{'PASS' if passed else 'FAIL'}] {title} / {name}: {detail}")
    print(f"\nreport: {REPORT}")
    print("RESULT:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
