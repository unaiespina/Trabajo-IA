"""Lab 3 Phase 2 baseline for UCI Bike Sharing hourly data.

Run from the repository root:
    python src/lab3_phase2.py
    python src/lab3_phase2.py --data data/bike+sharing+dataset/hour.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CATEGORY_LEVELS = {
    "season": [1, 2, 3, 4],  # UCI mapping: winter, spring, summer, fall
    "yr": [0, 1],
    "mnth": list(range(1, 13)),
    "holiday": [0, 1],
    "weekday": list(range(7)),
    "workingday": [0, 1],
    "weathersit": [1, 2, 3, 4],
}
NUMERIC_FEATURES = [
    "temp",
    "hum",
    "windspeed",
    "hour_sin",
    "hour_cos",
    "is_rush_hour",
]
ALPHAS = [0.1, 1.0, 10.0, 100.0]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode nominal/calendar fields and derive hourly patterns."""
    features = pd.DataFrame(index=frame.index)
    for column, levels in CATEGORY_LEVELS.items():
        values = pd.to_numeric(frame[column], errors="raise").astype(int)
        for level in levels[1:]:  # drop first level; Ridge includes an intercept
            features[f"{column}_{level}"] = (values == level).astype(float)

    hour = pd.to_numeric(frame["hr"], errors="raise").astype(float)
    features["temp"] = pd.to_numeric(frame["temp"], errors="raise")
    features["hum"] = pd.to_numeric(frame["hum"], errors="raise")
    features["windspeed"] = pd.to_numeric(frame["windspeed"], errors="raise")
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["is_rush_hour"] = (
        hour.isin([7, 8, 9, 17, 18, 19])
    ).astype(float)
    return features


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, alpha: float):
    """Fit standardized Ridge regression with a centered intercept."""
    x_mean = x_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    x_scale[x_scale == 0] = 1.0
    z_train = (x_train - x_mean) / x_scale

    y_mean = float(y_train.mean())
    centered_y = y_train - y_mean
    gram = z_train.T @ z_train
    coefficients = np.linalg.solve(
        gram + alpha * np.eye(gram.shape[0]), z_train.T @ centered_y
    )
    return x_mean, x_scale, y_mean, coefficients


def predict(model, x_values: np.ndarray) -> np.ndarray:
    x_mean, x_scale, y_mean, coefficients = model
    return np.maximum(0.0, y_mean + ((x_values - x_mean) / x_scale) @ coefficients)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": float(1 - np.sum(errors**2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/bike+sharing+dataset/hour.csv"),
        help="Path to the hourly UCI CSV (default: %(default)s)",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    required = {"dteday", "hr", "casual", "registered", "cnt", *CATEGORY_LEVELS, "temp", "hum", "windspeed"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df["dteday"] = pd.to_datetime(df["dteday"], errors="raise")
    df = df.sort_values(["dteday", "hr"], kind="stable").reset_index(drop=True)
    if df[list(required)].isna().any().any():
        raise ValueError("Missing values found in required columns; add a documented imputation step.")
    if not (df["casual"] + df["registered"] == df["cnt"]).all():
        raise ValueError("Expected cnt to equal casual + registered; review the target/leakage assumptions.")

    unique_dates = np.sort(df["dteday"].unique())
    train_boundary = unique_dates[int(np.floor(0.70 * len(unique_dates)))]
    test_boundary = unique_dates[int(np.floor(0.80 * len(unique_dates)))]
    train_mask = df["dteday"] < train_boundary
    validation_mask = (df["dteday"] >= train_boundary) & (df["dteday"] < test_boundary)
    train_validation_mask = df["dteday"] < test_boundary
    test_mask = df["dteday"] >= test_boundary

    features = build_features(df)
    target = df["cnt"].to_numpy(dtype=float)
    x_train = features.loc[train_mask].to_numpy(dtype=float)
    y_train = target[train_mask.to_numpy()]
    x_validation = features.loc[validation_mask].to_numpy(dtype=float)
    y_validation = target[validation_mask.to_numpy()]

    validation_results = []
    for alpha in ALPHAS:
        model = fit_ridge(x_train, y_train, alpha)
        result = metrics(y_validation, predict(model, x_validation))
        validation_results.append({"alpha": alpha, **result})
    selected = min(validation_results, key=lambda row: row["mae"])

    x_train_validation = features.loc[train_validation_mask].to_numpy(dtype=float)
    y_train_validation = target[train_validation_mask.to_numpy()]
    x_test = features.loc[test_mask].to_numpy(dtype=float)
    y_test = target[test_mask.to_numpy()]
    final_model = fit_ridge(x_train_validation, y_train_validation, selected["alpha"])
    y_pred = predict(final_model, x_test)
    final_metrics = metrics(y_test, y_pred)

    test_rows = df.loc[test_mask, ["dteday", "hr", "weathersit", "workingday"]].copy()
    test_rows["actual"] = y_test.astype(int)
    test_rows["predicted"] = np.rint(y_pred).astype(int)
    test_rows["error"] = test_rows["predicted"] - test_rows["actual"]
    test_rows["absolute_error"] = test_rows["error"].abs()
    worst = test_rows.nlargest(8, "absolute_error")
    worst["dteday"] = worst["dteday"].dt.strftime("%Y-%m-%d")

    output = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "train_rows": int(train_mask.sum()),
        "validation_rows": int(validation_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "train_dates": [str(df.loc[train_mask, "dteday"].min().date()), str((pd.Timestamp(train_boundary) - pd.Timedelta(days=1)).date())],
        "validation_dates": [str(pd.Timestamp(train_boundary).date()), str((pd.Timestamp(test_boundary) - pd.Timedelta(days=1)).date())],
        "test_start": str(pd.Timestamp(test_boundary).date()),
        "feature_count": int(features.shape[1]),
        "validation_alphas": validation_results,
        "selected_alpha": selected["alpha"],
        "test_metrics": final_metrics,
        "largest_test_errors": worst.to_dict(orient="records"),
    }
    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()

