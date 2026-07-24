"""Utilities for lightweight false-positive filtering over DAS event candidates."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

EPS = 1e-8

FEATURE_COLUMNS = [
    "score",
    "energy_z",
    "energy_rms",
    "semblance",
    "support_count",
    "support_fraction",
    "pick_dispersion_s",
    "support_time_span_s",
    "peak_width_s",
    "peak_to_background",
    "peak_to_second_peak",
    "local_kurtosis",
    "mean_neighbor_corr",
    "moveout_slope_s_per_channel",
    "moveout_r2",
    "max_channel_energy_fraction",
    "top_quartile_energy_fraction",
    "band_1_3_rel_power",
    "band_3_6_rel_power",
    "band_6_8_rel_power",
    "band_8_12_rel_power",
    "band_6_8_to_1_12_ratio",
]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def parse_label(value: Any) -> int | None:
    if value in {None, ""}:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip().lower()
    if text in {"ignored", "ignore", "ignorado", "skip", "unlabeled", "unlabelled"}:
        return None
    if text in {"1", "true", "positive", "event", "keep"}:
        return 1
    if text in {"0", "false", "negative", "noise", "reject"}:
        return 0
    raise ValueError(f"Unsupported label value: {value!r}")


def coerce_float(value: Any) -> float:
    if value in {None, ""}:
        return 0.0
    return float(value)


def build_feature_matrix(rows: list[dict[str, Any]], feature_columns: list[str] | None = None) -> np.ndarray:
    feature_columns = feature_columns or FEATURE_COLUMNS
    matrix = np.asarray(
        [[coerce_float(row.get(column)) for column in feature_columns] for row in rows],
        dtype=np.float64,
    )
    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be 2D.")
    return matrix


def labels_from_rows(rows: list[dict[str, Any]]) -> np.ndarray:
    labels: list[int] = []
    for row in rows:
        label = parse_label(row.get("label"))
        if label is None:
            raise ValueError("All rows used for training/evaluation must include a label column.")
        labels.append(label)
    return np.asarray(labels, dtype=np.int64)


def split_rows_by_day_or_file(
    rows: list[dict[str, Any]],
    holdout_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        return [], []
    holdout_fraction = min(max(holdout_fraction, 0.0), 0.9)
    if holdout_fraction <= 0.0:
        return list(rows), []

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("date") or row.get("source_filename") or row.get("sample_path") or row.get("sample_id") or "")
        groups.setdefault(key, []).append(row)

    ordered_keys = sorted(groups.keys())
    holdout_group_count = max(1, int(math.ceil(len(ordered_keys) * holdout_fraction)))
    holdout_keys = set(ordered_keys[-holdout_group_count:])

    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    for key in ordered_keys:
        if key in holdout_keys:
            holdout_rows.extend(groups[key])
        else:
            train_rows.extend(groups[key])
    return train_rows, holdout_rows


def heuristic_accept(event: dict[str, Any]) -> bool:
    support_fraction = coerce_float(event.get("support_fraction"))
    semblance = coerce_float(event.get("semblance"))
    pick_dispersion_s = coerce_float(event.get("pick_dispersion_s"))
    neighbor_corr = coerce_float(event.get("mean_neighbor_corr"))
    band_6_8_ratio = coerce_float(event.get("band_6_8_to_1_12_ratio"))
    max_channel_energy_fraction = coerce_float(event.get("max_channel_energy_fraction"))
    moveout_r2 = coerce_float(event.get("moveout_r2"))
    return bool(
        support_fraction >= 0.10
        and semblance >= 0.20
        and pick_dispersion_s <= 0.30
        and neighbor_corr >= 0.05
        and band_6_8_ratio <= 0.45
        and max_channel_energy_fraction <= 0.35
        and moveout_r2 >= 0.05
    )


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accepted": int(np.sum(y_pred == 1)),
        "rejected": int(np.sum(y_pred == 0)),
    }


def build_model(model_type: str, random_state: int):
    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for the false-positive filter. Install it from requirements.txt."
        ) from exc

    if model_type == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)),
            ]
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
        )
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=random_state,
        )
    if model_type == "xgboosting":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is required for --model-type xgboosting. Install it from requirements.txt.") from exc

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def predict_scores(model: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1].astype(np.float64, copy=False)
    if hasattr(model, "decision_function"):
        margins = np.asarray(model.decision_function(features), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-margins))
    predictions = np.asarray(model.predict(features), dtype=np.float64)
    return predictions


def feature_importance_map(model: Any, feature_columns: list[str]) -> dict[str, float]:
    estimator = model
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=np.float64)).reshape(-1)
    else:
        values = np.zeros(len(feature_columns), dtype=np.float64)
    return {name: float(value) for name, value in zip(feature_columns, values, strict=False)}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
