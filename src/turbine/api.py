"""HTTP API. Run with: uvicorn turbine.api:app"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import Predictor

app = FastAPI(title="Wind turbine generator failure", version="0.1.0")


class Batch(BaseModel):
    rows: list[dict[str, float | None]] = Field(min_length=1, max_length=1000, description="Each row holds V1 to V40.")


@lru_cache
def predictor() -> Predictor:
    return Predictor()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch, model: Annotated[Predictor, Depends(predictor)]) -> dict:
    try:
        results = model(pd.DataFrame(batch.rows))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"threshold": model.threshold, "results": results.to_dict(orient="records")}
