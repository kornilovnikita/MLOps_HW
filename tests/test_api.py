import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops.api import app


@pytest.fixture
def client(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, model, listing):
    expected = model.predict(pd.DataFrame([listing]))[0]
    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(expected)


def test_predict_rejects_invalid_latitude(client, listing):
    response = client.post("/predict", json={**listing, "latitude": 91})
    assert response.status_code == 422
