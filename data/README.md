# Data files

Place the assessment-provided files here before running the project:

- `train_test.csv` — labeled development data containing `posted_rate`.
- `validation.csv` — 12,000 unlabeled loads requiring final predictions.
- `validation-predictions-template.csv` — submission template with `load_id,predicted_rate`.
- `december-chart-inputs.csv` — 31 fixed December rows used for the required chart.
- `score.py` — if the assessment package provides it, keep it at the repository root or use the path expected by the supplied README.

The CSV files are intentionally ignored by Git so the public repository contains code and instructions rather than assessment data.
