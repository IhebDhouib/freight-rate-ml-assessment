# Freight Posted Rate — ML Engineer Assessment

Reproducible solution for the freight-rate prediction assessment.

The assessment uses `train_test.csv` as labeled development data, asks the candidate to choose the validation strategy, and then requires predictions for **every row** in `validation.csv`. The final submission CSV must contain exactly `load_id,predicted_rate`.

## Design choices

### 1. Chronological validation

The code does **not** use a random 80/20 split. It reserves the final labeled calendar month as an internal holdout and trains on all earlier labeled months. If the supplied development data runs January–October, this becomes:

```text
Jan–Sep  -> train / time-series CV
October  -> internal holdout
Nov–Dec  -> hidden final-scoring data in validation.csv
```

This better matches the real prediction direction: future loads are predicted from past labeled data.

### 2. Leakage-safe 7-day and 30-day rate trends

The model keeps historical target information, but only in a form that can be reproduced safely at scoring time. It builds **7-day and 30-day rolling rate-per-mile (RPM)** features for pickup, delivery, lane, and the global market.

During labeled training, each row only uses RPM from **earlier calendar dates**; the current date is excluded. For an internal holdout, the whole holdout receives a **frozen history snapshot** built only from the training side of the split. After model selection, a final snapshot is built from all labeled development data and reused for every hidden November/December row. Therefore the model never requires hidden `posted_rate` values from `validation.csv`.

This gives the model historical pricing context while matching the batch-scoring conditions of the assessment.

### 3. Missing values are imputed, not dropped

Final-scoring rows must all receive a prediction. Numeric fields are median-imputed and categorical fields are most-frequent-imputed inside the sklearn pipeline. This prevents the scoring dataset from shrinking because of missing values.

### 4. Separate December-chart model

The supplied `december-chart-inputs.csv` has only:

```text
pickup, delivery, distance, equipment, weight, date, predicted_rate
```

It does **not** contain coordinates, `market_index`, or `quote_signal`. The repository therefore trains a second, chart-compatible model using only fields that are genuinely available in that file. It does not fill unavailable market signals with arbitrary zeroes.

The main 12,000-row scoring model still uses the richer fields available in `validation.csv`.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── models/
├── outputs/
├── reports/
│   ├── report_outline.md
│   └── assets/
├── scripts/
│   └── run_all.sh
├── src/
│   ├── eda.py
│   ├── features.py
│   ├── history_features.py
│   ├── modeling.py
│   ├── predict_december_chart.py
│   ├── predict_validation.py
│   ├── report_assets.py
│   └── train.py
└── tests/
    └── test_features.py
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\\Scripts\\activate         # Windows

pip install -r requirements.txt
```

Place the assessment data in `data/`:

```text
data/train_test.csv
data/validation.csv
data/validation-predictions-template.csv
data/december-chart-inputs.csv
```

The raw assessment CSV files are ignored by Git by default.

## Run step by step

### 1. Explore the labeled data

```bash
python -m src.eda
```

Output:

```text
outputs/eda_summary.txt
```

### 2. Train and validate

```bash
python -m src.train
```

This performs:

1. inference-safe cleaning and date/lane feature engineering;
2. leakage-safe 7-day/30-day historical RPM features;
3. chronological last-month holdout with a frozen pre-holdout history snapshot;
4. candidate comparison using MAE, RMSE, and R²;
5. date-aware TimeSeriesSplit MAE where each fold uses only its training-side history;
6. refit of the selected model family on all labeled development data;
7. training of a separate chart-compatible model.

Generated artifacts:

```text
models/freight_rate_main.joblib
models/freight_rate_chart.joblib
models/history_snapshot.joblib
outputs/model_comparison_main.csv
outputs/model_comparison_chart.csv
outputs/internal_validation_main.csv
outputs/internal_validation_chart.csv
outputs/training_metrics.json
```

### 3. Produce the required 12,000 final predictions

```bash
python -m src.predict_validation
```

Output:

```text
outputs/validation_predictions.csv
```

The script checks that:

- the output row count matches `validation.csv`;
- template IDs match the scoring file in the same order;
- columns are exactly `load_id,predicted_rate`;
- there are no missing/non-finite predictions.

### 4. Fill the fixed December chart inputs

```bash
python -m src.predict_december_chart
```

Output:

```text
outputs/december-chart-inputs-filled.csv
```

Then run the assessment-provided `score.py` according to the official assessment README. `score.py` was not included in this repository template, so its exact CLI is intentionally not guessed here.

### 5. Generate optional report figures

```bash
python -m src.report_assets
```

### One-command run

```bash
./scripts/run_all.sh
```

## Tests

```bash
pytest -q
```

## Submission checklist

- [ ] Public/accessible GitHub repository with this code, dependencies, and run instructions.
- [ ] `validation_predictions.csv` with exactly `load_id,predicted_rate` and every required load.
- [ ] PDF or DOCX report explaining the validation split and containing the fixed December chart from the supplied `score.py`.
- [ ] 2–3 minute Loom covering EDA findings, data-quality handling, model choice, validation strategy, and key code.

A report outline is available at `reports/report_outline.md`.
