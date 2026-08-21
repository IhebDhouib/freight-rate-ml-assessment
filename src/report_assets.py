"""Generate report-ready charts for the freight-rate assessment."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ASSETS_DIR = Path("reports/assets")
OUTPUTS_DIR = Path("outputs")
MODELS_DIR = Path("models")


def save_model_comparison():
    path = OUTPUTS_DIR / "model_comparison_main.csv"

    if not path.exists():
        print(f"Skipping model comparison: {path} not found")
        return

    df = pd.read_csv(path).sort_values("mae")

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        df["model"],
        df["mae"]
    )

    plt.ylabel("Mean Absolute Error ($)")
    plt.xlabel("Model")
    plt.title("Model Comparison on October Holdout")

    # Add MAE values above bars
    for bar, value in zip(bars, df["mae"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${value:.0f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(
        ASSETS_DIR / "01_model_comparison_mae.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()


def save_actual_vs_predicted():
    path = OUTPUTS_DIR / "internal_validation_main.csv"

    if not path.exists():
        print(f"Skipping actual vs predicted: {path} not found")
        return

    df = pd.read_csv(path)

    actual = df["actual_rate"]
    predicted = df["predicted_rate"]

    lo = min(actual.min(), predicted.min())
    hi = max(actual.max(), predicted.max())

    plt.figure(figsize=(7, 7))

    plt.scatter(
        actual,
        predicted,
        alpha=0.25,
        s=14
    )

    # Perfect prediction line
    plt.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
        linewidth=1.5
    )

    plt.xlabel("Actual Posted Rate ($)")
    plt.ylabel("Predicted Posted Rate ($)")
    plt.title("October Holdout: Predicted vs Actual Freight Rates")

    plt.tight_layout()
    plt.savefig(
        ASSETS_DIR / "02_validation_predicted_vs_actual.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()


def save_residual_distribution():
    path = OUTPUTS_DIR / "internal_validation_main.csv"

    if not path.exists():
        return

    df = pd.read_csv(path)

    residuals = (
        df["actual_rate"]
        - df["predicted_rate"]
    )

    plt.figure(figsize=(8, 5))

    plt.hist(
        residuals,
        bins=60
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1.5
    )

    plt.xlabel("Prediction Error: Actual - Predicted ($)")
    plt.ylabel("Number of Loads")
    plt.title("October Holdout: Prediction Error Distribution")

    plt.tight_layout()
    plt.savefig(
        ASSETS_DIR / "03_residual_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()


def save_feature_importance():
    model_path = MODELS_DIR / "freight_rate_main.joblib"

    if not model_path.exists():
        print(f"Skipping feature importance: {model_path} not found")
        return

    pipeline = joblib.load(model_path)

    preprocessor = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]

    # Names after preprocessing / one-hot encoding
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importance_values = estimator.feature_importances_

    elif hasattr(estimator, "coef_"):
        importance_values = np.abs(
            np.asarray(estimator.coef_).ravel()
        )

    else:
        print(
            "Selected estimator does not expose "
            "feature_importances_ or coef_."
        )
        return

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values
    })

    # Clean sklearn prefixes such as num__ and cat__
    importance["feature"] = (
        importance["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    importance = (
        importance
        .sort_values("importance", ascending=False)
        .head(15)
        .sort_values("importance")
    )

    plt.figure(figsize=(9, 7))

    plt.barh(
        importance["feature"],
        importance["importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title("XGBoost: Top 15 Predictive Features")

    plt.tight_layout()
    plt.savefig(
        ASSETS_DIR / "04_feature_importance.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # Also save values for the report / inspection
    importance.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        OUTPUTS_DIR / "feature_importance.csv",
        index=False
    )


def save_december_predictions():
    path = OUTPUTS_DIR / "december-chart-inputs-filled.csv"

    if not path.exists():
        print(f"Skipping December chart: {path} not found")
        return

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    plt.figure(figsize=(10, 5))

    plt.plot(
        df["date"],
        df["predicted_rate"],
        marker="o",
        markersize=4,
        linewidth=1.8
    )

    mean_rate = df["predicted_rate"].mean()

    plt.axhline(
        mean_rate,
        linestyle="--",
        linewidth=1.2,
        label=f"December average: ${mean_rate:,.0f}"
    )

    plt.xlabel("Date")
    plt.ylabel("Predicted Freight Rate ($)")
    plt.title(
        "December Predicted Rate — "
        "Lexington to Fort Wayne"
    )

    plt.xticks(rotation=45)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "05_december_prediction_trend.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating report charts...")

    save_model_comparison()
    save_actual_vs_predicted()
    save_residual_distribution()
    save_feature_importance()
    save_december_predictions()

    print("\nGenerated report assets:")

    for path in sorted(ASSETS_DIR.glob("*.png")):
        print(f"  {path}")


if __name__ == "__main__":
    main()