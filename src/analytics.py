"""Temporal wildlife event grouping, activity pattern analytics, and Plotly visualizations."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import ExifTags, Image

from src.config import load_config
from src.utils import get_logger

logger = get_logger("vanadrishti.analytics")

# Map EXIF tag IDs once
_EXIF_NAME_TO_TAG = {name: tag for tag, name in ExifTags.TAGS.items()}
_DATE_TAGS = [
    _EXIF_NAME_TO_TAG.get("DateTimeOriginal"),
    _EXIF_NAME_TO_TAG.get("DateTimeDigitized"),
    _EXIF_NAME_TO_TAG.get("DateTime"),
]

# Common camera-trap / smartphone filename timestamp patterns
_FILENAME_PATTERNS = [
    (re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})[-_T ](\d{2})[-_:]?(\d{2})[-_:]?(\d{2})"), "%Y%m%d%H%M%S"),
    (re.compile(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})"), "%Y%m%d%H%M%S"),
]


def get_timestamp(image: Optional[Image.Image], filename: Optional[str] = None) -> Optional[datetime]:
    """Extract capture timestamp from image EXIF metadata or filename patterns.

    Args:
        image: Open PIL Image (may be None if only filename parsing is desired).
        filename: Optional original filename to inspect when EXIF is absent.

    Returns:
        Parsed datetime object, or None if no valid timestamp was found.
    """
    if image is not None:
        try:
            exif = image.getexif()
            if exif:
                # Check standard EXIF IFD and sub-IFD (ExifOffset = 34665)
                candidates: list[str] = []
                for tag_id in _DATE_TAGS:
                    if tag_id and tag_id in exif:
                        candidates.append(str(exif[tag_id]))
                if 34665 in exif:
                    sub_ifd = exif.get_ifd(34665)
                    for tag_id in _DATE_TAGS:
                        if tag_id and tag_id in sub_ifd:
                            candidates.append(str(sub_ifd[tag_id]))

                for raw_dt in candidates:
                    cleaned = raw_dt.strip().replace("\x00", "")
                    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                        try:
                            return datetime.strptime(cleaned, fmt)
                        except ValueError:
                            continue
        except Exception as exc:
            logger.debug("EXIF timestamp extraction failed: %s", exc)

    if filename:
        for pattern, fmt in _FILENAME_PATTERNS:
            match = pattern.search(filename)
            if match:
                digits = "".join(match.groups())
                try:
                    return datetime.strptime(digits, fmt)
                except ValueError:
                    continue

    return None


def build_events(df: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    """Group consecutive detections of the same species at the same camera within `gap_minutes`.

    Args:
        df: Detections DataFrame containing at least `species` and `timestamp`.
            Optional columns: `camera_id`, `confidence`, `image_name`.
        gap_minutes: Independence threshold in minutes between consecutive photos.

    Returns:
        DataFrame of independent wildlife capture events.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "camera_id",
                "species",
                "start_time",
                "end_time",
                "image_count",
                "max_confidence",
                "hour",
                "group_size",
            ]
        )

    work = df.copy()
    if "camera_id" not in work.columns:
        work["camera_id"] = "default_cam"
    work["camera_id"] = work["camera_id"].fillna("default_cam").astype(str).replace("", "default_cam")

    if "confidence" not in work.columns:
        work["confidence"] = 1.0

    if "animal_count" not in work.columns:
        work["animal_count"] = 1
    work["animal_count"] = pd.to_numeric(work["animal_count"], errors="coerce").fillna(1).astype(int)

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")

    valid = work[work["timestamp"].notna()].sort_values(["camera_id", "species", "timestamp"]).copy()
    missing = work[work["timestamp"].isna()].copy()

    events: list[dict[str, Any]] = []
    event_counter = 1

    if not valid.empty:
        gap = pd.Timedelta(minutes=gap_minutes)
        for (cam_id, species), grp in valid.groupby(["camera_id", "species"], sort=False):
            grp = grp.sort_values("timestamp")
            time_diffs = grp["timestamp"].diff()
            new_event_flags = time_diffs.isna() | (time_diffs > gap)
            grp["local_event"] = new_event_flags.cumsum()

            for _, ev_grp in grp.groupby("local_event", sort=True):
                start_ts = ev_grp["timestamp"].iloc[0]
                end_ts = ev_grp["timestamp"].iloc[-1]
                events.append(
                    {
                        "event_id": f"EVT_{event_counter:04d}",
                        "camera_id": cam_id,
                        "species": species,
                        "start_time": start_ts,
                        "end_time": end_ts,
                        "image_count": int(len(ev_grp)),
                        "max_confidence": round(float(ev_grp["confidence"].max()), 4),
                        "hour": int(start_ts.hour),
                        "group_size": int(ev_grp["animal_count"].max()),
                    }
                )
                event_counter += 1

    for _, row in missing.iterrows():
        events.append(
            {
                "event_id": f"EVT_{event_counter:04d}",
                "camera_id": row["camera_id"],
                "species": row["species"],
                "start_time": pd.NaT,
                "end_time": pd.NaT,
                "image_count": 1,
                "max_confidence": round(float(row["confidence"]), 4),
                "hour": None,
                "group_size": int(row["animal_count"]),
            }
        )
        event_counter += 1

    return pd.DataFrame(events)


def hourly_activity(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate independent event counts per hour (0-23) per species."""
    if events.empty or "hour" not in events.columns:
        return pd.DataFrame(columns=["species", "hour", "events"])

    valid = events[events["hour"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=["species", "hour", "events"])

    valid["hour"] = valid["hour"].astype(int)
    species_list = sorted(valid["species"].unique())
    full_index = pd.MultiIndex.from_product([species_list, range(24)], names=["species", "hour"])
    counts = valid.groupby(["species", "hour"]).size().reindex(full_index, fill_value=0).reset_index(name="events")
    return counts


def _hour_in_window(hour: int, start_h: int, end_h: int) -> bool:
    """Check if `hour` lies in [start_h, end_h), supporting midnight wrap-around."""
    if start_h < end_h:
        return start_h <= hour < end_h
    return hour >= start_h or hour < end_h


def classify_activity_pattern(
    species_events: pd.DataFrame,
    windows: Optional[dict[str, list[int]]] = None,
) -> str:
    """Classify species diel activity pattern from event hours.

    Categories:
      - Nocturnal: >= 60% of events occur in the night window
      - Diurnal: >= 60% of events occur in the day window
      - Crepuscular: >= 50% of events occur during dawn + dusk windows
      - Cathemeral: active across multiple periods without a single dominant guild
    """
    if species_events.empty or "hour" not in species_events.columns:
        return "Insufficient data"

    hours = species_events["hour"].dropna().astype(int).tolist()
    if not hours:
        return "Insufficient data"

    if windows is None:
        try:
            windows = load_config().get("activity_windows")
        except Exception:
            windows = None
    if windows is None:
        windows = {
            "dawn": [5, 8],
            "day": [8, 17],
            "dusk": [17, 20],
            "night": [20, 5],
        }

    total = float(len(hours))
    n_dawn = sum(1 for h in hours if _hour_in_window(h, *windows["dawn"]))
    n_day = sum(1 for h in hours if _hour_in_window(h, *windows["day"]))
    n_dusk = sum(1 for h in hours if _hour_in_window(h, *windows["dusk"]))
    n_night = sum(1 for h in hours if _hour_in_window(h, *windows["night"]))

    p_night = n_night / total
    p_day = n_day / total
    p_crep = (n_dawn + n_dusk) / total

    if p_night >= 0.60:
        return "Nocturnal"
    if p_day >= 0.60:
        return "Diurnal"
    if p_crep >= 0.50:
        return "Crepuscular"
    return "Cathemeral"


def species_richness(events: pd.DataFrame) -> int:
    """Return number of distinct identified species in events."""
    if events.empty:
        return 0
    filtered = events[~events["species"].astype(str).str.startswith("Uncertain")]
    return int(filtered["species"].nunique())


def relative_abundance_index(
    events: pd.DataFrame,
    total_camera_days: Optional[float] = None,
) -> tuple[pd.DataFrame, Optional[float]]:
    """Compute Relative Abundance Index (events per 100 camera-days) per species.

    If `total_camera_days` is not provided, estimates camera-days per camera from
    min-to-max event timestamps (at least 1 day per camera when >=2 timestamps span >= 1s
    or when only 1 day is sampled). Returns (rai_df, camera_days_used).
    """
    if events.empty:
        return pd.DataFrame(columns=["species", "independent_events", "rai_per_100_cam_days"]), None

    counts = events.groupby("species").size().reset_index(name="independent_events")

    cam_days = total_camera_days
    if cam_days is None:
        valid_ts = events[events["start_time"].notna()]
        if valid_ts.empty:
            counts["rai_per_100_cam_days"] = None
            return counts, None
        per_cam_days = 0.0
        for _, grp in valid_ts.groupby("camera_id"):
            span_days = (grp["start_time"].max() - grp["start_time"].min()).total_seconds() / 86400.0
            per_cam_days += max(1.0, span_days)
        cam_days = round(per_cam_days, 2)

    if cam_days <= 0:
        counts["rai_per_100_cam_days"] = None
        return counts, None

    counts["rai_per_100_cam_days"] = ((counts["independent_events"] / cam_days) * 100.0).round(2)
    counts = counts.sort_values("independent_events", ascending=False).reset_index(drop=True)
    return counts, cam_days


def plot_hourly_activity(events: pd.DataFrame, polar: bool = False) -> go.Figure:
    """Build a Plotly hourly activity chart (bar or 24-hour polar plot)."""
    hourly = hourly_activity(events)
    if hourly.empty:
        fig = go.Figure()
        fig.update_layout(title="Hourly Activity (No timestamped detections available)")
        return fig

    if polar:
        hourly = hourly.copy()
        hourly["theta"] = hourly["hour"] * 15.0  # 360 / 24
        fig = px.line_polar(
            hourly,
            r="events",
            theta="theta",
            color="species",
            line_close=True,
            title="24-Hour Diel Activity Pattern (Polar)",
        )
        fig.update_layout(
            polar=dict(
                angularaxis=dict(
                    tickmode="array",
                    tickvals=[h * 15 for h in range(0, 24, 3)],
                    ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)],
                    direction="clockwise",
                    rotation=90,
                )
            )
        )
        return fig

    fig = px.bar(
        hourly,
        x="hour",
        y="events",
        color="species",
        barmode="stack",
        title="Hourly Wildlife Activity (Independent Events)",
        labels={"hour": "Hour of Day (0-23)", "events": "Independent Events"},
    )
    fig.update_xaxes(dtick=2)
    return fig


def plot_species_counts(events: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of independent capture events per species."""
    if events.empty:
        fig = go.Figure()
        fig.update_layout(title="Species Event Counts (No detections)")
        return fig

    counts = events.groupby("species").size().reset_index(name="events").sort_values("events", ascending=True)
    fig = px.bar(
        counts,
        x="events",
        y="species",
        orientation="h",
        title="Independent Capture Events by Species",
        labels={"events": "Independent Events", "species": "Species"},
        color="events",
        color_continuous_scale="Greens",
    )
    fig.update_layout(coloraxis_showscale=False)
    return fig


def plot_species_camera_heatmap(events: pd.DataFrame) -> go.Figure:
    """Build a species-by-camera detection heatmap."""
    if events.empty:
        fig = go.Figure()
        fig.update_layout(title="Species by Camera Heatmap (No detections)")
        return fig

    pivot = events.pivot_table(
        index="species",
        columns="camera_id",
        values="event_id",
        aggfunc="count",
        fill_value=0,
    )
    fig = px.imshow(
        pivot,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlGn",
        title="Independent Events by Species and Camera",
        labels={"x": "Camera ID", "y": "Species", "color": "Events"},
    )
    return fig
