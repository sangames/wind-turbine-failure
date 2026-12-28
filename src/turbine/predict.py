"""Score new sensor rows with the saved model."""

from __future__ import annotations

import json
from pathlib import Path

import keras
import pandas as pd

from .data import check_features
from .prepare import Preparer

MODELS = Path(__file__).resolve().parents[2] / "models"


class Predictor:
    def __init__(self, folder: Path = MODELS) -> None:
        settings = json.loads((folder / "settings.json").read_text())
        self.threshold = float(settings["threshold"])
        self.preparer = Preparer.load(folder / "preparer.json")
        self.model = keras.saving.load_model(folder / "model.keras")

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        """One result per row: the failure score, and whether it is high enough to inspect."""
        rows = self.preparer.transform(check_features(frame))
        scores = self.model.predict(rows, batch_size=1024, verbose=0).ravel()
        return pd.DataFrame({"failure_score": scores.astype(float), "inspect": scores >= self.threshold}, index=frame.index)
