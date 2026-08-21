from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.features import (
    BASE_CATEGORICAL,
    CHART_NUMERIC,
    prepare_base_frame,
    validate_required_columns,
)
from src.history_features import apply_history_snapshot


def generate_december_chart(
    result: pd.DataFrame,
    chart_output: Path,
) -> None:
    """Generate the fixed December prediction chart."""

    chart_df = result.copy()

    if "date" not in chart_df.columns:
        raise ValueError("The December chart input must contain a 'date' column.")

    if "predicted_rate" not in chart_df.columns:
        raise ValueError("No predicted_rate column available for charting.")

    chart_df["date"] = pd.to_datetime(
        chart_df["date"],
        errors="raise",
    )

    chart_df = chart_df.sort_values("date").reset_index(drop=True)

    mean_rate = chart_df["predicted_rate"].mean()
    min_rate = chart_df["predicted_rate"].min()
    max_rate = chart_df["predicted_rate"].max()

    chart_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(figsize=(11, 5.5))

    plt.plot(
        chart_df["date"],
        chart_df["predicted_rate"],
        marker="o",
        markersize=4,
        linewidth=2,
        label="Predicted rate",
    )

    plt.axhline(
        mean_rate,
        linestyle="--",
        linewidth=1.2,
        label=f"December mean: ${mean_rate:,.0f}",
    )

    plt.title(
        "Fixed December Freight Rate Prediction\n"
        "Lexington → Fort Wayne | Dry Van | 360 miles | 32,000 lb"
    )

    plt.xlabel("Date")
    plt.ylabel("Predicted Rate ($)")

    plt.xticks(rotation=45)

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        chart_output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved December chart to {chart_output}")
    print(
        f"December prediction statistics: "
        f"mean=${mean_rate:,.2f}, "
        f"min=${min_rate:,.2f}, "
        f"max=${max_rate:,.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/december-chart-inputs.csv",
        help="Path to the 31-row December chart input CSV.",
    )

    parser.add_argument(
        "--model",
        default="models/freight_rate_chart.joblib",
        help="Path to the trained chart-compatible model.",
    )

    parser.add_argument(
        "--history",
        default="models/history_snapshot.joblib",
        help="Path to the frozen historical RPM snapshot.",
    )

    parser.add_argument(
        "--output",
        default="outputs/december-chart-inputs-filled.csv",
        help="Path for the filled December prediction CSV.",
    )

    parser.add_argument(
        "--chart-output",
        default="reports/assets/fixed_december_prediction_chart.png",
        help="Path for the generated December prediction chart.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. LOAD DECEMBER INPUT
    # ------------------------------------------------------------------

    raw = pd.read_csv(args.input)

    print(f"Loaded {len(raw):,} December chart rows.")

    # ------------------------------------------------------------------
    # 2. BASE PREPROCESSING
    # ------------------------------------------------------------------

    prepared = prepare_base_frame(
        raw,
        training=False,
    )

    validate_required_columns(
        prepared,
        chart_mode=True,
        include_history=False,
    )

    if len(prepared) != len(raw):
        raise RuntimeError(
            "Chart preprocessing changed the row count."
        )

    # ------------------------------------------------------------------
    # 3. ADD FROZEN HISTORICAL FEATURES
    # ------------------------------------------------------------------

    snapshot = joblib.load(args.history)

    prepared = apply_history_snapshot(
        prepared,
        snapshot,
    )

    validate_required_columns(
        prepared,
        chart_mode=True,
        include_history=True,
    )

    # ------------------------------------------------------------------
    # 4. LOAD MODEL & PREDICT
    # ------------------------------------------------------------------

    model = joblib.load(args.model)

    model_features = (
        CHART_NUMERIC
        + BASE_CATEGORICAL
    )

    pred = model.predict(
        prepared[model_features]
    )

    pred = np.asarray(
        pred,
        dtype=float,
    )

    # Avoid invalid negative freight rates
    pred = np.clip(
        pred,
        0.01,
        None,
    )

    # ------------------------------------------------------------------
    # 5. SAVE FILLED DECEMBER CSV
    # ------------------------------------------------------------------

    result = raw.copy()

    if "predicted_rate" not in result.columns:
        result["predicted_rate"] = np.nan

    result["predicted_rate"] = pred

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output,
        index=False,
    )

    print(
        f"Saved {len(result):,} chart predictions to {output}"
    )

    print(
        f"History snapshot cutoff: "
        f"{snapshot.cutoff_date.date()}"
    )

    # ------------------------------------------------------------------
    # 6. GENERATE FIXED DECEMBER CHART
    # ------------------------------------------------------------------

    chart_output = Path(
        args.chart_output
    )

    generate_december_chart(
        result=result,
        chart_output=chart_output,
    )


if __name__ == "__main__":
    main()