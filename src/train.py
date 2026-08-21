
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from src.features import (
    BASE_CATEGORICAL,
    CHART_NUMERIC,
    MAIN_NUMERIC,
    TARGET,
    prepare_base_frame,
    validate_required_columns,
)
from src.history_features import add_past_rolling_features, apply_history_snapshot, fit_history_snapshot
from src.modeling import make_pipeline, model_candidates, regression_metrics


def temporal_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Use the final labeled calendar month as an untouched internal holdout."""
    periods = df["date"].dt.to_period("M")
    unique_months = sorted(periods.unique())
    if len(unique_months) < 2:
        raise ValueError("Need at least two calendar months for temporal validation.")

    holdout_month = unique_months[-1]
    train = df.loc[periods < holdout_month].copy()
    holdout = df.loc[periods == holdout_month].copy()

    if train.empty or holdout.empty:
        raise ValueError("Temporal split produced an empty train or holdout set.")
    return train, holdout, str(holdout_month)


def build_split_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build train features and a frozen-history validation view without leakage."""
    train_feat = add_past_rolling_features(train_df)
    snapshot = fit_history_snapshot(train_df)
    validation_feat = apply_history_snapshot(validation_df, snapshot)
    return train_feat, validation_feat


def evaluate_candidates(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[str, list[dict], object, np.ndarray]:
    train_feat, holdout_feat = build_split_features(train_df, holdout_df)

    x_train = train_feat[numeric_cols + categorical_cols]
    y_train = train_feat[TARGET]
    x_val = holdout_feat[numeric_cols + categorical_cols]
    y_val = holdout_feat[TARGET]

    rows: list[dict] = []
    fitted: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in model_candidates().items():
        pipe = make_pipeline(estimator, numeric_cols, categorical_cols)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_val)
        metrics = regression_metrics(y_val, pred)
        rows.append({"model": name, **metrics.as_dict()})
        fitted[name] = pipe
        predictions[name] = pred
        print(
            f"{name:16s} R²={metrics.r2:8.4f} "
            f"MAE={metrics.mae:10.2f} RMSE={metrics.rmse:10.2f}"
        )

    rows.sort(key=lambda r: r["mae"])
    best_name = rows[0]["model"]
    return best_name, rows, fitted[best_name], predictions[best_name]


def rolling_cv_mae(
    df: pd.DataFrame,
    model_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[float]:
    """Date-aware TimeSeriesSplit inside pre-holdout labeled data.

    Each validation fold receives a frozen target-history snapshot from only the
    training dates in that fold, rather than using earlier targets from the validation
    fold itself.
    """
    unique_dates = np.array(sorted(pd.to_datetime(df["date"]).dt.normalize().unique()))
    if len(unique_dates) < 6:
        return []

    n_splits = min(5, max(2, len(unique_dates) // 20))
    splitter = TimeSeriesSplit(n_splits=n_splits)

    scores: list[float] = []
    candidates = model_candidates()

    for fold, (tr_date_idx, va_date_idx) in enumerate(splitter.split(unique_dates), start=1):
        tr_dates = set(unique_dates[tr_date_idx])
        va_dates = set(unique_dates[va_date_idx])
        fold_train = df[df["date"].dt.normalize().isin(tr_dates)].copy()
        fold_val = df[df["date"].dt.normalize().isin(va_dates)].copy()

        train_feat, val_feat = build_split_features(fold_train, fold_val)

        estimator = clone(candidates[model_name])
        pipe = make_pipeline(estimator, numeric_cols, categorical_cols)
        pipe.fit(train_feat[numeric_cols + categorical_cols], train_feat[TARGET])
        pred = pipe.predict(val_feat[numeric_cols + categorical_cols])
        mae = regression_metrics(val_feat[TARGET], pred).mae
        scores.append(mae)
        print(f"CV fold {fold}: MAE={mae:.2f}")
    return scores


def train_one_model(
    df: pd.DataFrame,
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_path: Path,
    label: str,
    outputs_dir: Path,
) -> dict:
    train_df, holdout_df, holdout_month = temporal_holdout(df)

    print(f"\n=== {label}: internal holdout {holdout_month} ===")
    best_name, comparison, _best_holdout_pipe, holdout_pred = evaluate_candidates(
        train_df, holdout_df, numeric_cols, categorical_cols
    )

    print(f"Selected {best_name} by lowest holdout MAE.")
    cv_scores = rolling_cv_mae(
        train_df,
        best_name,
        numeric_cols,
        categorical_cols,
    )

    validation_output = pd.DataFrame(
        {
            "date": holdout_df["date"].astype(str),
            "actual_rate": holdout_df[TARGET].to_numpy(),
            "predicted_rate": holdout_pred,
        }
    )
    if "load_id" in holdout_df.columns:
        validation_output.insert(0, "load_id", holdout_df["load_id"].to_numpy())
    validation_output.to_csv(outputs_dir / f"internal_validation_{label}.csv", index=False)

    pd.DataFrame(comparison).to_csv(outputs_dir / f"model_comparison_{label}.csv", index=False)

    # Refit selected model family on ALL labeled development rows. Training history
    # features remain past-only for each row.
    full_feat = add_past_rolling_features(df)
    final_estimator = model_candidates()[best_name]
    final_pipe = make_pipeline(final_estimator, numeric_cols, categorical_cols)
    final_pipe.fit(full_feat[numeric_cols + categorical_cols], full_feat[TARGET])
    joblib.dump(final_pipe, model_path)

    selected_holdout_metrics = next(r for r in comparison if r["model"] == best_name)
    return {
        "label": label,
        "holdout_month": holdout_month,
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(holdout_df)),
        "full_development_rows": int(len(df)),
        "selected_model": best_name,
        "holdout_metrics": selected_holdout_metrics,
        "candidate_metrics": comparison,
        "pre_holdout_cv_mae": cv_scores,
        "pre_holdout_cv_mae_mean": float(np.mean(cv_scores)) if cv_scores else None,
        "pre_holdout_cv_mae_std": float(np.std(cv_scores)) if cv_scores else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train_test.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    outputs_dir = Path(args.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data)
    df = prepare_base_frame(raw, training=True)
    validate_required_columns(df, chart_mode=False, include_history=False)
    validate_required_columns(df, chart_mode=True, include_history=False)

    print(f"Development rows after target/distance cleaning: {len(df):,}")
    print(f"Date range: {df['date'].min().date()} -> {df['date'].max().date()}")

    # One frozen snapshot from all labeled development history is reused by both
    # final-scoring models.
    history_snapshot = fit_history_snapshot(df)
    joblib.dump(history_snapshot, models_dir / "history_snapshot.joblib")

    main_metrics = train_one_model(
        df,
        numeric_cols=MAIN_NUMERIC,
        categorical_cols=BASE_CATEGORICAL,
        model_path=models_dir / "freight_rate_main.joblib",
        label="main",
        outputs_dir=outputs_dir,
    )

    chart_metrics = train_one_model(
        df,
        numeric_cols=CHART_NUMERIC,
        categorical_cols=BASE_CATEGORICAL,
        model_path=models_dir / "freight_rate_chart.joblib",
        label="chart",
        outputs_dir=outputs_dir,
    )

    metrics = {
        "history_snapshot_cutoff": str(history_snapshot.cutoff_date.date()),
        "main_model": main_metrics,
        "chart_model": chart_metrics,
    }
    with open(outputs_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved:")
    print("  models/freight_rate_main.joblib")
    print("  models/freight_rate_chart.joblib")
    print("  models/history_snapshot.joblib")
    print("  outputs/training_metrics.json")


if __name__ == "__main__":
    main()
