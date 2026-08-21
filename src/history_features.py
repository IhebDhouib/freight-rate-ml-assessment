
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import HISTORY_NUMERIC, TARGET

GROUP_SPECS = {
    "pickup": "pickup_rpm",
    "delivery": "delivery_rpm",
    "lane": "lane_rpm",
}
WINDOWS = (7, 30)


@dataclass
class HistorySnapshot:
    cutoff_date: pd.Timestamp
    group_values: dict[str, dict[int, dict[str, float]]]
    global_values: dict[int, float]


def _daily_rpm(history: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    cols = ["date", "rate_per_mile"] if group_col is None else [group_col, "date", "rate_per_mile"]
    x = history[cols].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    by = ["date"] if group_col is None else [group_col, "date"]
    return x.groupby(by, dropna=False, as_index=False)["rate_per_mile"].median()


def _rolling_daily_table(history: pd.DataFrame, group_col: str, window_days: int, feature_name: str) -> pd.DataFrame:
    """Return one feature value per group/date using only earlier calendar dates."""
    daily = _daily_rpm(history, group_col).sort_values([group_col, "date"]).reset_index(drop=True)
    pieces = []
    window = f"{window_days}D"

    for key, g in daily.groupby(group_col, dropna=False, sort=False):
        g = g.sort_values("date").copy()
        # closed='left' excludes the current date entirely. This is stricter than
        # shift(1) on row-level data and avoids same-day target leakage.
        rolled = (
            g.set_index("date")["rate_per_mile"]
            .rolling(window=window, closed="left", min_periods=1)
            .mean()
        )
        part = g[[group_col, "date"]].copy()
        part[feature_name] = rolled.to_numpy()
        pieces.append(part)

    if not pieces:
        return pd.DataFrame(columns=[group_col, "date", feature_name])
    return pd.concat(pieces, ignore_index=True)


def _global_rolling_table(history: pd.DataFrame, window_days: int, feature_name: str) -> pd.DataFrame:
    daily = _daily_rpm(history, None).sort_values("date").reset_index(drop=True)
    daily[feature_name] = (
        daily.set_index("date")["rate_per_mile"]
        .rolling(window=f"{window_days}D", closed="left", min_periods=1)
        .mean()
        .to_numpy()
    )
    return daily[["date", feature_name]]


def add_past_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add past-only rolling RPM features to labeled development rows.

    Each row is enriched using historical *daily median* RPM from dates strictly
    before that row's date. Multiple loads on the same date therefore cannot leak
    target information into one another.
    """
    if TARGET not in df.columns or "rate_per_mile" not in df.columns:
        raise ValueError("Labeled data with posted_rate/rate_per_mile is required.")

    out = df.copy()
    out["date_key"] = pd.to_datetime(out["date"]).dt.normalize()

    for group_col, prefix in GROUP_SPECS.items():
        for days in WINDOWS:
            feature = f"{prefix}_{days}d"
            table = _rolling_daily_table(df, group_col, days, feature)
            table = table.rename(columns={"date": "date_key"})
            out = out.merge(table, on=[group_col, "date_key"], how="left", sort=False)

    for days in WINDOWS:
        feature = f"global_rpm_{days}d"
        table = _global_rolling_table(df, days, feature).rename(columns={"date": "date_key"})
        out = out.merge(table, on="date_key", how="left", sort=False)

    # Hierarchical fallbacks preserve useful history when a lane is sparse/new.
    for days in WINDOWS:
        out[f"pickup_rpm_{days}d"] = out[f"pickup_rpm_{days}d"].fillna(out[f"global_rpm_{days}d"])
        out[f"delivery_rpm_{days}d"] = out[f"delivery_rpm_{days}d"].fillna(out[f"global_rpm_{days}d"])
        out[f"lane_rpm_{days}d"] = (
            out[f"lane_rpm_{days}d"]
            .fillna(out[f"pickup_rpm_{days}d"])
            .fillna(out[f"delivery_rpm_{days}d"])
            .fillna(out[f"global_rpm_{days}d"])
        )

    out = out.drop(columns=["date_key"])
    # Ensure expected columns always exist; early-history NaNs are handled by the model imputer.
    for col in HISTORY_NUMERIC:
        if col not in out.columns:
            out[col] = np.nan
    return out


def fit_history_snapshot(history: pd.DataFrame) -> HistorySnapshot:
    """Create a frozen 7d/30d lookup from the latest labeled date.

    The snapshot only uses labeled development history. It is safe to apply to every
    hidden scoring row, including future dates for which posted_rate is unavailable.
    """
    if history.empty:
        raise ValueError("Cannot fit a history snapshot on empty data.")
    if "rate_per_mile" not in history.columns:
        raise ValueError("history must contain rate_per_mile.")

    h = history.copy()
    h["date_key"] = pd.to_datetime(h["date"]).dt.normalize()
    cutoff = h["date_key"].max()

    group_values: dict[str, dict[int, dict[str, float]]] = {g: {} for g in GROUP_SPECS}
    global_values: dict[int, float] = {}

    for days in WINDOWS:
        start = cutoff - pd.Timedelta(days=days)
        recent = h[(h["date_key"] > start) & (h["date_key"] <= cutoff)].copy()
        if recent.empty:
            recent = h.copy()

        daily_global = (
            recent.groupby("date_key", as_index=False)["rate_per_mile"].median()
        )
        global_values[days] = float(daily_global["rate_per_mile"].mean())

        for group_col in GROUP_SPECS:
            daily = (
                recent.groupby([group_col, "date_key"], dropna=False, as_index=False)["rate_per_mile"]
                .median()
            )
            vals = daily.groupby(group_col, dropna=False)["rate_per_mile"].mean()
            group_values[group_col][days] = {
                str(k): float(v) for k, v in vals.items() if pd.notna(k) and pd.notna(v)
            }

    return HistorySnapshot(
        cutoff_date=pd.Timestamp(cutoff),
        group_values=group_values,
        global_values=global_values,
    )


def apply_history_snapshot(df: pd.DataFrame, snapshot: HistorySnapshot) -> pd.DataFrame:
    """Attach frozen history features to unlabeled/future rows."""
    out = df.copy()

    for group_col, prefix in GROUP_SPECS.items():
        keys = out[group_col].astype("string")
        for days in WINDOWS:
            feature = f"{prefix}_{days}d"
            mapping = snapshot.group_values[group_col][days]
            out[feature] = keys.map(mapping).astype(float)

    for days in WINDOWS:
        global_feature = f"global_rpm_{days}d"
        out[global_feature] = float(snapshot.global_values[days])
        out[f"pickup_rpm_{days}d"] = out[f"pickup_rpm_{days}d"].fillna(out[global_feature])
        out[f"delivery_rpm_{days}d"] = out[f"delivery_rpm_{days}d"].fillna(out[global_feature])
        out[f"lane_rpm_{days}d"] = (
            out[f"lane_rpm_{days}d"]
            .fillna(out[f"pickup_rpm_{days}d"])
            .fillna(out[f"delivery_rpm_{days}d"])
            .fillna(out[global_feature])
        )

    return out
