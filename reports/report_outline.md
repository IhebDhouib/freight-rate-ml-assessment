# Freight Posted Rate Prediction — Report Outline

> Convert the final report to PDF or DOCX for submission. Replace every placeholder below with results produced by your run.

## 1. Objective

Predict `posted_rate` for every load in the hidden `validation.csv` dataset while using only information available at prediction time.

## 2. Data exploration and quality

Summarize:

- development date range and row count;
- target distribution (`posted_rate`);
- equipment and lane coverage;
- missing values and duplicates;
- suspicious/invalid distances or weights;
- any temporal drift visible across months.

Explain that missing feature values are imputed inside the sklearn pipeline rather than dropping final-scoring rows.

## 3. Feature engineering

Main scoring model:

- raw geography: pickup/delivery latitude and longitude;
- load characteristics: distance, absolute weight, equipment;
- market signals: market_index and quote_signal;
- categorical pickup, delivery, and lane;
- calendar and cyclical date features.

Explain how 7-day and 30-day historical rate-per-mile features were made leakage-safe: each labeled row uses only earlier dates, while internal holdouts and final Nov/Dec scoring use a frozen snapshot built only from the available labeled history.

## 4. Training and validation split

Use a chronological holdout: train on all labeled months before the final labeled month and validate on the final labeled calendar month. The code determines this automatically, which should resolve to October if `train_test.csv` spans January–October.

Explain why this is preferred to a random split: the final scoring data occurs later in time (November–December), so the validation setup should mimic forecasting into a future period.

Also report the TimeSeriesSplit MAE from the pre-holdout training period.

## 5. Model selection

Paste the contents of `outputs/model_comparison_main.csv` and explain that the model with the lowest validation MAE was selected. Include R² and RMSE as secondary diagnostics.

Add:

- selected model: **[fill after training]**
- validation MAE: **[fill]**
- validation RMSE: **[fill]**
- validation R²: **[fill]**

Optional figures:

- `reports/assets/model_comparison_mae.png`
- `reports/assets/validation_predicted_vs_actual.png`

## 6. Final training and hidden predictions

After model-family selection, refit the selected pipeline on all labeled development rows, then predict every row in `validation.csv`.

Confirm:

- output filename: `validation_predictions.csv`;
- exactly 12,000 rows;
- exactly two columns: `load_id,predicted_rate`;
- no missing or non-finite predictions.

## 7. Fixed December prediction chart

The supplied `december-chart-inputs.csv` does not contain `market_index`, `quote_signal`, or coordinates. Therefore the project trains a second chart-compatible model using only fields available in that file rather than inventing missing market inputs.

Run `python -m src.predict_december_chart`, then use the assessment-provided `score.py` exactly as instructed by the supplied assessment README to generate the fixed December chart. Insert that chart here.

**[Insert fixed December chart produced by score.py]**

## 8. Limitations

Mention any observed distribution shift, rare/unseen lanes, missing market inputs, and the fact that the hidden November/December labels are not available for local scoring.
