from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train_test.csv")
    parser.add_argument("--output", default="outputs/eda_summary.txt")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    lines = []
    lines.append(f"shape: {df.shape}")
    lines.append(f"columns: {list(df.columns)}")
    if "date" in df.columns:
        lines.append(f"date range: {df['date'].min()} -> {df['date'].max()}")
        lines.append("rows by month:")
        lines.append(df["date"].dt.to_period("M").value_counts().sort_index().to_string())
    lines.append("\nmissing values:")
    lines.append(df.isna().sum().sort_values(ascending=False).to_string())
    lines.append("\nduplicate rows: " + str(int(df.duplicated().sum())))
    if "posted_rate" in df.columns:
        lines.append("\nposted_rate summary:")
        lines.append(df["posted_rate"].describe().to_string())
    if "equipment" in df.columns:
        lines.append("\nequipment counts:")
        lines.append(df["equipment"].value_counts(dropna=False).to_string())

    text = "\n".join(lines)
    print(text)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
