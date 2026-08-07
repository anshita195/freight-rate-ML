"""Shared data cleaning and feature engineering for the freight rate model."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_LEVELS = ["Dry Van", "Reefer", "Flatbed"]


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data-quality issues without dropping rows.

    Issues found during EDA:
      * `weight` has ~0.6% missing values and a small number of negative
        values that are almost certainly sign-entry errors (the magnitude
        matches the rest of the legitimate weight distribution).
      * `market_index` has ~0.8% missing values.
    Both are numeric and imputed with the median (computed on the frame
    passed in during training; validation/December frames reuse the
    training medians via `medians` argument in `engineer_features`).
    """
    out = df.copy()
    if "weight" in out.columns:
        out["weight"] = out["weight"].abs()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
    return out


def engineer_features(df: pd.DataFrame, medians: dict, use_signals: bool) -> pd.DataFrame:
    """Build the model-ready feature frame.

    use_signals=True includes market_index / quote_signal (available for
    train/validation). use_signals=False excludes them (they are not
    provided for the December forecast rows), relying instead on
    seasonality (month, day-of-week, day-of-year) and the lane/equipment
    features to capture rate trend.
    """
    out = clean_frame(df)

    out["weight"] = out["weight"].fillna(medians["weight"])
    if use_signals:
        out["market_index"] = out["market_index"].fillna(medians["market_index"])

    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)

    out["log_distance"] = np.log1p(out["distance"])
    out["log_weight"] = np.log1p(out["weight"])

    for lvl in EQUIPMENT_LEVELS:
        out[f"equip_{lvl.replace(' ', '_')}"] = (out["equipment"] == lvl).astype(int)

    feature_cols = [
        "distance",
        "log_distance",
        "weight",
        "log_weight",
        "month",
        "day_of_week",
        "day_of_year",
        "week_of_year",
    ] + [f"equip_{lvl.replace(' ', '_')}" for lvl in EQUIPMENT_LEVELS]

    if use_signals:
        feature_cols += ["market_index", "quote_signal"]

    return out[feature_cols]
