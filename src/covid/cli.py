"""Command line entry points for the HW1 reproduction.

Examples (run from the repository root)::

    set PYTHONPATH=src
    python -m covid.cli eda
    python -m covid.cli sweep --k 5
    python -m covid.cli train --model closed_form --alpha 1.0 --top-k 60
    python -m covid.cli verify
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from .data import TARGET_COLUMN, load_test, load_train
from .evaluate import cross_validate
from .features import CorrelationSelector, StandardScaler
from .metrics import rmse  # noqa: F401  (kept for symmetry with docs)
from .model import GradientDescentRegressor, LinearRegression
from .nn import MLPRegressor

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAIN_PATH = REPO_ROOT / "data" / "raw" / "covid.train_new.csv"
TEST_PATH = REPO_ROOT / "data" / "raw" / "covid.test_un.csv"
SUBMISSION_PATH = REPO_ROOT / "submission.csv"
REPORT_PATH = REPO_ROOT / "reports" / "model_card.json"

MODELS = ("closed_form", "gd", "mlp")


def make_model(name: str, alpha: float):
    if name == "closed_form":
        return LinearRegression(l2=alpha)
    if name == "gd":
        return GradientDescentRegressor(l2=alpha, lr=0.1, epochs=3000)
    if name == "mlp":
        return MLPRegressor(
            l2=alpha,
            hidden=(256, 128),
            lr=5e-4,
            epochs=1500,
            batch_size=64,
            patience=100,
            seed=0,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def _load(args: argparse.Namespace):
    train = load_train(args.train)
    test = load_test(args.test)
    return train, test


def cmd_eda(args: argparse.Namespace) -> int:
    train, test = _load(args)
    y = train.target
    assert y is not None
    print(f"train rows           : {train.n_samples}")
    print(f"train features       : {train.n_features}")
    print(f"test rows            : {test.n_samples}")
    print(f"target column        : {TARGET_COLUMN}")
    print(f"target mean / std    : {y.mean():.4f} / {y.std():.4f}")
    print(f"target min / max     : {y.min():.4f} / {y.max():.4f}")
    baseline = rmse(y, np.full_like(y, y.mean()))
    print(f"RMSE, constant mean  : {baseline:.4f}")
    prev_idx = train.feature_names.index("tested_positive.3")
    prev = train.features[:, prev_idx]
    print(f"RMSE, copy yesterday : {rmse(y, prev):.4f}")
    print(f"corr(yesterday, y)   : {np.corrcoef(prev, y)[0, 1]:.4f}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    train, _ = _load(args)
    assert train.target is not None
    print(f"{'model':<12}{'alpha':>8}{'top_k':>8}{'mean RMSE':>12}{'std':>10}")
    best = (float("inf"), None)
    top_ks = [None] + [int(v) for v in args.top_k.split(",")] if args.top_k else [None]
    for model_name in args.models.split(","):
        for alpha in [float(v) for v in args.alphas.split(",")]:
            for top_k in top_ks:
                result = cross_validate(
                    lambda: make_model(model_name, alpha),
                    train.features,
                    train.target,
                    k=args.k,
                    seed=args.seed,
                    top_k=top_k,
                )
                print(f"{model_name:<12}{alpha:>8.3f}{str(top_k):>8}{result.mean_rmse:>12.4f}{result.std_rmse:>10.4f}")
                if result.mean_rmse < best[0]:
                    best = (result.mean_rmse, (model_name, alpha, top_k))
    print(f"\nbest: mean RMSE {best[0]:.4f} with {best[1]}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    train, test = _load(args)
    assert train.target is not None
    X, y = train.features, train.target

    cv = cross_validate(
        lambda: make_model(args.model, args.alpha),
        X,
        y,
        k=args.k,
        seed=args.seed,
        top_k=args.top_k,
    )

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    selected = None
    if args.top_k is not None:
        selector = CorrelationSelector(args.top_k).fit(X_scaled, y)
        X_scaled = selector.transform(X_scaled)
        selected = selector.selected_names(train.feature_names)
    model = make_model(args.model, args.alpha)
    model.fit(X_scaled, y)

    X_test = scaler.transform(test.features)
    if selected is not None:
        X_test = selector.transform(X_test)
    predictions = np.clip(model.predict(X_test), 0.0, None)
    if not np.isfinite(predictions).all():
        raise RuntimeError("model produced non-finite predictions")

    submission = pd.DataFrame({"id": test.ids, "value": predictions})
    submission_path = pathlib.Path(args.submission)
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_path, index=False)

    card = {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_column": TARGET_COLUMN,
        "model": args.model,
        "alpha_l2": args.alpha,
        "top_k": args.top_k,
        "n_features_used": int(X_scaled.shape[1]),
        "n_train": train.n_samples,
        "n_test": test.n_samples,
        "cv_k": args.k,
        "cv_seed": args.seed,
        "cv_mean_rmse": round(cv.mean_rmse, 6),
        "cv_std_rmse": round(cv.std_rmse, 6),
        "cv_fold_rmse": [round(v, 6) for v in cv.fold_rmse],
        "train_fit_rmse": round(rmse(y, model.predict(X_scaled)), 6),
        "prediction_min": round(float(predictions.min()), 6),
        "prediction_max": round(float(predictions.max()), 6),
        "selected_features": selected,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"file       : {submission_path}")
    print(f"rows       : {len(submission)}")
    print(f"cv RMSE    : {cv.mean_rmse:.4f} +/- {cv.std_rmse:.4f} (k={args.k})")
    print(f"train RMSE : {card['train_fit_rmse']:.4f}")
    print(f"pred range : [{predictions.min():.3f}, {predictions.max():.3f}]")
    print(f"model card : {report_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    _, test = _load(args)
    submission = pd.read_csv(args.submission)
    problems: list[str] = []
    if list(submission.columns) != ["id", "value"]:
        problems.append(f"columns must be ['id', 'value'], got {list(submission.columns)}")
    if len(submission) != test.n_samples:
        problems.append(f"expected {test.n_samples} rows, got {len(submission)}")
    if not submission["id"].equals(pd.Series(test.ids)):
        problems.append("id column does not match test ids in the original order")
    if not np.isfinite(submission["value"].to_numpy(dtype=float)).all():
        problems.append("value column contains NaN or infinity")
    if submission["value"].min() < 0:
        problems.append("value column contains negative predictions")
    if problems:
        print("INVALID")
        for problem in problems:
            print(" -", problem)
        return 1
    print("VALID")
    print(f"rows       : {len(submission)}")
    print(f"value range: [{submission['value'].min():.4f}, {submission['value'].max():.4f}]")
    print(f"value mean : {submission['value'].mean():.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="covid", description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_PATH), help="training CSV path")
    parser.add_argument("--test", default=str(TEST_PATH), help="test CSV path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("eda", help="print dataset facts and baselines").set_defaults(func=cmd_eda)

    sweep = sub.add_parser("sweep", help="grid-search alpha and top_k with k-fold CV")
    sweep.add_argument("--models", default="closed_form")
    sweep.add_argument("--alphas", default="0,1,10,100")
    sweep.add_argument("--top-k", default="")
    sweep.add_argument("--k", type=int, default=5)
    sweep.add_argument("--seed", type=int, default=0)
    sweep.set_defaults(func=cmd_sweep)

    train = sub.add_parser("train", help="fit on all training rows and write submission.csv")
    train.add_argument("--model", choices=MODELS, default="closed_form")
    train.add_argument("--alpha", type=float, default=1.0)
    train.add_argument("--top-k", type=int, default=None)
    train.add_argument("--k", type=int, default=5)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--submission", default=str(SUBMISSION_PATH))
    train.add_argument("--report", default=str(REPORT_PATH))
    train.set_defaults(func=cmd_train)

    verify = sub.add_parser("verify", help="check submission.csv format and coverage")
    verify.add_argument("--submission", default=str(SUBMISSION_PATH))
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
