"""Fill gaps and scale. Fitted on training rows only, and saved as plain JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES


@dataclass(frozen=True)
class Preparer:
    median: list[float]
    mean: list[float]
    scale: list[float]

    @classmethod
    def fit(cls, features: pd.DataFrame) -> "Preparer":
        median = features[FEATURES].median()
        filled = features[FEATURES].fillna(median)
        scale = filled.std(ddof=0).replace(0, 1)
        return cls(median.tolist(), filled.mean().tolist(), scale.tolist())

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        values = features[FEATURES].to_numpy(dtype="float64")
        values = np.where(np.isnan(values), self.median, values)
        return ((values - self.mean) / self.scale).astype("float32")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> "Preparer":
        return cls(**json.loads(path.read_text()))
