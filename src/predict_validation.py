"""Predict every row in validation.csv and fill the required submission template."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import BASE_CATEGORICAL, MAIN_NUMERIC, prepare_base_frame, validate_required_columns
from src.history_features import apply_history_snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", default="data/validation.csv")
    parser.add_argument("--template", default="data/validation-predictions-template.csv")
    parser.add_argument("--model", default="models/freight_rate_main.joblib")
    parser.add_argument("--history", default="models/history_snapshot.joblib")
    parser.add_argument("--output", default="outputs/validation_predictions.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.validation)
    original_count = len(raw)
    prepared = prepare_base_frame(raw, training=False)
    validate_required_columns(prepared, chart_mode=False, include_history=False)

    if len(prepared) != original_count:
        raise RuntimeError("Inference preprocessing changed the row count; this is not allowed.")

    snapshot = joblib.load(args.history)
    prepared = apply_history_snapshot(prepared, snapshot)
    validate_required_columns(prepared, chart_mode=False, include_history=True)

    model = joblib.load(args.model)
    pred = model.predict(prepared[MAIN_NUMERIC + BASE_CATEGORICAL])
    pred = np.clip(np.asarray(pred, dtype=float), 0.01, None)

    template = pd.read_csv(args.template)
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Template must contain exactly: load_id,predicted_rate")
    if len(template) != original_count:
        raise ValueError(f"Template has {len(template)} rows, validation has {original_count}.")
    if "load_id" not in raw.columns:
        raise ValueError("validation.csv must contain load_id.")
    if not template["load_id"].astype(str).equals(raw["load_id"].astype(str)):
        raise ValueError("Template load_id order does not exactly match validation.csv.")

    template["predicted_rate"] = pred

    if template["predicted_rate"].isna().any():
        raise RuntimeError("Submission contains missing predictions.")
    if not np.isfinite(template["predicted_rate"]).all():
        raise RuntimeError("Submission contains non-finite predictions.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(output, index=False)

    print(f"Saved {len(template):,} predictions to {output}")
    print(f"History snapshot cutoff: {snapshot.cutoff_date.date()}")
    print(f"Prediction range: {pred.min():.2f} -> {pred.max():.2f}")


if __name__ == "__main__":
    main()
