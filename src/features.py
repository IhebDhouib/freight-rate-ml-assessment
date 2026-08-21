from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "posted_rate"
ID_COL = "load_id"

BASE_CATEGORICAL = ["pickup", "delivery", "equipment", "lane"]
DATE_NUMERIC = [
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "day_of_year",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]

# Features physically present (or directly derivable) in validation.csv.
MAIN_BASE_NUMERIC = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    *DATE_NUMERIC,
]

# december-chart-inputs.csv does not contain coordinates, market_index, or quote_signal.
CHART_BASE_NUMERIC = ["distance", "weight", *DATE_NUMERIC]

# Leakage-safe historical target features. They are built from PAST labeled
# rate_per_mile values during training and from a frozen snapshot of the latest
# labeled history at inference time.
HISTORY_NUMERIC = [
    "pickup_rpm_7d",
    "pickup_rpm_30d",
    "delivery_rpm_7d",
    "delivery_rpm_30d",
    "lane_rpm_7d",
    "lane_rpm_30d",
    "global_rpm_7d",
    "global_rpm_30d",
]

MAIN_NUMERIC = [*MAIN_BASE_NUMERIC, *HISTORY_NUMERIC]
CHART_NUMERIC = [*CHART_BASE_NUMERIC, *HISTORY_NUMERIC]


def prepare_base_frame(df: pd.DataFrame, *, training: bool = False) -> pd.DataFrame:
    """Clean only what is safe to reproduce at inference time.

    Important: validation rows are never dropped for missing feature values. Missing
    numeric/categorical values are handled later by sklearn imputers inside the model
    pipeline. During training, only rows with an unusable target or invalid distance
    are removed.
    """
    out = df.copy()

    if "date" not in out.columns:
        raise ValueError("Input data must contain a 'date' column.")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    if out["date"].isna().any():
        bad = int(out["date"].isna().sum())
        raise ValueError(f"Found {bad} rows with invalid/missing dates.")

    if "weight" in out.columns:
        out["weight"] = pd.to_numeric(out["weight"], errors="coerce").abs()

    if "distance" in out.columns:
        out["distance"] = pd.to_numeric(out["distance"], errors="coerce")

    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Derived lane is available in both development and final-scoring data.
    out["lane"] = (
        out.get("pickup", pd.Series(index=out.index, dtype="object")).astype("string").fillna("UNKNOWN")
        + "__TO__"
        + out.get("delivery", pd.Series(index=out.index, dtype="object")).astype("string").fillna("UNKNOWN")
    )

    # Calendar features. Cyclical variants let a model represent weekly/yearly patterns.
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["day_of_year"] = out["date"].dt.dayofyear
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)

    if training:
        if TARGET not in out.columns:
            raise ValueError(f"Training data must contain target column '{TARGET}'.")
        out[TARGET] = pd.to_numeric(out[TARGET], errors="coerce")
        out = out[out[TARGET].notna()].copy()
        if "distance" in out.columns:
            out = out[out["distance"].notna() & (out["distance"] > 0)].copy()
        out = out[out[TARGET] > 0].copy()
        out["rate_per_mile"] = out[TARGET] / out["distance"]

    if training:
        return out.sort_values("date").reset_index(drop=True)
    return out.reset_index(drop=True)


def validate_required_columns(
    df: pd.DataFrame,
    *,
    chart_mode: bool = False,
    include_history: bool = False,
) -> None:
    numeric = CHART_BASE_NUMERIC if chart_mode else MAIN_BASE_NUMERIC
    if include_history:
        numeric = [*numeric, *HISTORY_NUMERIC]
    required = set(BASE_CATEGORICAL + numeric + ["date"])
    missing = sorted(c for c in required if c not in df.columns)
    if missing:
        raise ValueError(f"Missing required columns after feature engineering: {missing}")
