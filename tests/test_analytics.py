"""Unit tests for independent event grouping and diel activity classification."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.analytics import build_events, classify_activity_pattern, hourly_activity, relative_abundance_index


def test_build_events_gap_grouping() -> None:
    """3 photos within 10 minutes -> 1 event; a photo 45 minutes later -> new event."""
    t0 = datetime(2026, 3, 15, 22, 0, 0)
    df = pd.DataFrame(
        [
            {"camera_id": "CAM_A", "species": "Tiger", "timestamp": t0, "confidence": 0.85},
            {"camera_id": "CAM_A", "species": "Tiger", "timestamp": t0 + timedelta(minutes=4), "confidence": 0.92},
            {"camera_id": "CAM_A", "species": "Tiger", "timestamp": t0 + timedelta(minutes=10), "confidence": 0.88},
            # 45 minutes after t0+10m -> exceeds 30-min gap -> new independent event
            {"camera_id": "CAM_A", "species": "Tiger", "timestamp": t0 + timedelta(minutes=55), "confidence": 0.90},
            # Different species within 2 minutes -> separate event
            {"camera_id": "CAM_A", "species": "Chital", "timestamp": t0 + timedelta(minutes=2), "confidence": 0.80},
        ]
    )

    events = build_events(df, gap_minutes=30)
    tiger_events = events[events["species"] == "Tiger"].sort_values("start_time").reset_index(drop=True)
    chital_events = events[events["species"] == "Chital"].reset_index(drop=True)

    assert len(tiger_events) == 2
    assert tiger_events.loc[0, "image_count"] == 3
    assert tiger_events.loc[0, "max_confidence"] == 0.92
    assert tiger_events.loc[1, "image_count"] == 1
    assert len(chital_events) == 1


def test_classify_activity_patterns() -> None:
    """Verify nocturnal, diurnal, crepuscular, and cathemeral classification."""
    nocturnal_ev = pd.DataFrame({"hour": [21, 22, 23, 1, 2, 3, 14]})
    diurnal_ev = pd.DataFrame({"hour": [9, 10, 11, 13, 15, 16, 22]})
    crepuscular_ev = pd.DataFrame({"hour": [5, 6, 7, 17, 18, 19, 12]})
    cathemeral_ev = pd.DataFrame({"hour": [2, 9, 12, 15, 21, 23]})

    assert classify_activity_pattern(nocturnal_ev) == "Nocturnal"
    assert classify_activity_pattern(diurnal_ev) == "Diurnal"
    assert classify_activity_pattern(crepuscular_ev) == "Crepuscular"
    assert classify_activity_pattern(cathemeral_ev) == "Cathemeral"

    hourly = hourly_activity(pd.DataFrame({"species": ["Tiger", "Tiger"], "hour": [22, 23]}))
    assert len(hourly) == 24
    assert int(hourly["events"].sum()) == 2

    ev_for_rai = pd.DataFrame(
        {
            "event_id": ["E1", "E2"],
            "camera_id": ["CAM_1", "CAM_1"],
            "species": ["Tiger", "Tiger"],
            "start_time": [datetime(2026, 1, 1, 22, 0), datetime(2026, 1, 11, 22, 0)],
        }
    )
    rai_df, cam_days = relative_abundance_index(ev_for_rai)
    assert cam_days == 10.0
    assert float(rai_df.iloc[0]["rai_per_100_cam_days"]) == 20.0
