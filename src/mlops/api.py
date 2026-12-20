"""API прогноза цены жилья."""

import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from mlops.pipeline import FEATURES


class Listing(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        str_min_length=1,
        allow_inf_nan=False,
    )

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float = Field(ge=0)
    bedrooms: int = Field(ge=0)
    beds: int = Field(ge=0)
    minimum_nights: int = Field(ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    if not path.is_file():
        raise RuntimeError(f"Нет модели {path}. Сначала запустите train.")

    with path.open("rb") as file:
        model = pickle.load(file)
    if not isinstance(model, Pipeline) or list(getattr(model, "feature_names_in_", [])) != FEATURES:
        raise RuntimeError("Модель не соответствует признакам API.")

    app.state.model = model
    yield


app = FastAPI(title="Прогноз цены жилья", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(listing: Listing, request: Request) -> Prediction:
    frame = pd.DataFrame([listing.model_dump()], columns=FEATURES)
    price = request.app.state.model.predict(frame)[0]
    return Prediction(prediction=float(price))
