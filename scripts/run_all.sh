#!/usr/bin/env bash
set -euo pipefail

python -m src.eda
python -m src.train
python -m src.predict_validation
python -m src.predict_december_chart
python -m src.report_assets

echo
echo "Done. Main deliverable: outputs/validation_predictions.csv"
echo "Chart inputs: outputs/december-chart-inputs-filled.csv"
