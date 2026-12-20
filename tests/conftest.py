import json
from pathlib import Path

import pandas as pd
import pytest

from mlops.pipeline import FEATURES, build_pipeline
from mlops.train import save_pipeline


@pytest.fixture
def listing():
    path = Path(__file__).resolve().parents[1] / "examples" / "listing.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(listing):
    rows = [
        {
            **listing,
            "listing_id": str(i // 2),
            "beds": 1 + i % 3,
            "room_type": "Private room" if i % 2 else "Entire home/apt",
            "price": 80 + i * 10,
        }
        for i in range(12)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def model(source):
    pipeline = build_pipeline().set_params(regressor__n_estimators=5, regressor__n_jobs=1)
    return pipeline.fit(source[FEATURES], source["price"])


@pytest.fixture
def model_path(tmp_path, model, source):
    path = tmp_path / "model.pkl"
    X = source[FEATURES]
    save_pipeline(model, path, X, model.predict(X))
    return path
