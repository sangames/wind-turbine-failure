import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from turbine.api import app
from turbine.data import FEATURES, check_features, load_labelled
from turbine.evaluate import best_threshold, report
from turbine.predict import MODELS, Predictor
from turbine.prepare import Preparer


@pytest.fixture
def rows():
    values = np.random.default_rng(0).normal(size=(30, len(FEATURES)))
    return pd.DataFrame(values, columns=FEATURES)


def test_missing_column_is_named(rows):
    with pytest.raises(ValueError, match="V7"):
        check_features(rows.drop(columns="V7"))


def test_text_is_refused(rows):
    with pytest.raises(ValueError, match="numbers"):
        check_features(rows.astype(object).assign(V1="high"))


def test_label_must_be_binary(rows, tmp_path):
    path = tmp_path / "rows.csv"
    rows.assign(Target=2).to_csv(path, index=False)
    with pytest.raises(ValueError, match="0 or 1"):
        load_labelled(path)


def test_gaps_use_training_medians(rows, tmp_path):
    preparer = Preparer.fit(rows)
    gap = rows.head(1).assign(V1=np.nan)
    filled = rows.head(1).assign(V1=rows["V1"].median())
    np.testing.assert_allclose(preparer.transform(gap), preparer.transform(filled))
    preparer.save(tmp_path / "p.json")
    assert Preparer.load(tmp_path / "p.json") == preparer


def test_threshold_separates_clear_cases():
    labels, scores = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    result = report(labels, scores, best_threshold(labels, scores))
    assert (result["failures_missed"], result["false_alarms"]) == (0, 0)


needs_model = pytest.mark.skipif(not (MODELS / "model.keras").exists(), reason="train the model first")


@needs_model
def test_column_order_does_not_change_the_score(rows):
    model = Predictor()
    pd.testing.assert_frame_equal(model(rows), model(rows[FEATURES[::-1]]))


@needs_model
def test_api(rows):
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    answer = client.post("/predict", json={"rows": rows.head(2).to_dict(orient="records")})
    assert answer.status_code == 200
    assert len(answer.json()["results"]) == 2
    assert client.post("/predict", json={"rows": [{"V1": 1.0}]}).status_code == 422
    assert client.post("/predict", json={"rows": []}).status_code == 422
