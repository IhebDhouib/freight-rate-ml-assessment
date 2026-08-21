import pandas as pd

from src.features import prepare_base_frame
from src.history_features import add_past_rolling_features, apply_history_snapshot, fit_history_snapshot


def test_inference_preparation_keeps_rows_and_adds_features():
    df = pd.DataFrame(
        {
            "load_id": ["A", "B"],
            "pickup": ["Lexington", "Savannah"],
            "delivery": ["Fort Wayne", "Raleigh"],
            "distance": [360.0, 500.0],
            "equipment": ["Dry Van", "Reefer"],
            "weight": [-32000.0, None],
            "date": ["2025-12-01", "2025-12-02"],
        }
    )
    out = prepare_base_frame(df, training=False)
    assert len(out) == 2
    assert out.loc[0, "weight"] == 32000.0
    assert "lane" in out.columns
    assert "dow_sin" in out.columns


def test_rolling_history_uses_only_prior_dates_and_snapshot_is_frozen():
    raw = pd.DataFrame(
        {
            "load_id": ["A", "B", "C"],
            "pickup": ["Lexington"] * 3,
            "delivery": ["Fort Wayne"] * 3,
            "distance": [100.0] * 3,
            "equipment": ["Dry Van"] * 3,
            "weight": [32000.0] * 3,
            "date": ["2025-10-01", "2025-10-02", "2025-10-03"],
            "posted_rate": [100.0, 200.0, 300.0],
        }
    )
    train = prepare_base_frame(raw, training=True)
    feat = add_past_rolling_features(train)

    # Day 1 has no prior target history. Day 2 sees only day 1 => 1.0 RPM.
    assert pd.isna(feat.loc[0, "pickup_rpm_7d"])
    assert feat.loc[1, "pickup_rpm_7d"] == 1.0
    # Day 3 sees day 1 and day 2 => mean of daily medians = 1.5 RPM.
    assert feat.loc[2, "pickup_rpm_7d"] == 1.5

    snap = fit_history_snapshot(train)
    future = prepare_base_frame(
        pd.DataFrame(
            {
                "pickup": ["Lexington", "Lexington"],
                "delivery": ["Fort Wayne", "Fort Wayne"],
                "distance": [100.0, 100.0],
                "equipment": ["Dry Van", "Dry Van"],
                "weight": [32000.0, 32000.0],
                "date": ["2025-11-01", "2025-12-01"],
            }
        ),
        training=False,
    )
    scored = apply_history_snapshot(future, snap)
    assert scored.loc[0, "pickup_rpm_7d"] == scored.loc[1, "pickup_rpm_7d"]
