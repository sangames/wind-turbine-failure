"""Load, check and split the sensor data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [f"V{i}" for i in range(1, 41)]
TARGET = "Target"
SEED = 42


def check_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the 40 sensor columns as numbers, or raise if the table does not fit."""
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing sensor columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The table has no rows.")
    try:
        values = frame[FEATURES].astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Sensor columns must hold numbers only.") from error
    return values.replace([np.inf, -np.inf], np.nan)


def load_labelled(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read a CSV that also holds the failure label (1 = failure)."""
    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise ValueError(f"{path} has no '{TARGET}' column.")
    labels = frame[TARGET]
    if not labels.isin([0, 1]).all():
        raise ValueError(f"'{TARGET}' must be 0 or 1 in every row.")
    return check_features(frame), labels.astype(int)


def split(features: pd.DataFrame, labels: pd.Series):
    """Hold back 20% for choosing the model and the threshold, keeping the failure share."""
    return train_test_split(features, labels, test_size=0.2, random_state=SEED, stratify=labels)
