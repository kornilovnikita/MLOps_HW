import pickle

import numpy as np
import pandas as pd

from mlops.pipeline import FEATURES, NUMERIC_FEATURES


def test_transform_and_predict(model, listing, source):
    X = pd.DataFrame([
        {**listing, "beds": None, "room_type": None},
        {**listing, "neighbourhood_cleansed": "Unseen district"},
    ])

    transformed = model.named_steps["preprocess"].transform(X)
    assert transformed.shape[0] == len(X)
    assert np.isfinite(transformed).all()
    assert transformed[0, NUMERIC_FEATURES.index("beds")] == source["beds"].median()

    predictions = model.predict(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_preserves_predictions(model_path, model, source):
    with model_path.open("rb") as file:
        restored = pickle.load(file)

    X = source[FEATURES]
    np.testing.assert_allclose(restored.predict(X), model.predict(X))
