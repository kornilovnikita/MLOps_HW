"""Обучение и сохранение модели прогноза цены жилья."""

import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from mlops.data import S3_BUCKET, S3_KEY, read_s3_csv
from mlops.pipeline import FEATURES, build_pipeline

RANDOM_STATE = 42


def split_data(source: pd.DataFrame):
    """Разделяем данные по объявлениям, чтобы их строки оставались в одной выборке."""
    missing = sorted(set(FEATURES + ["price", "listing_id"]) - set(source.columns))
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(missing)}")

    prices = pd.to_numeric(source["price"], errors="coerce")
    ids = source["listing_id"].astype("string").str.strip()
    valid = np.isfinite(prices) & ids.notna() & ids.ne("")
    X = source.loc[valid, FEATURES]
    y = prices.loc[valid]
    groups = ids.loc[valid]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train, test = next(splitter.split(X, y, groups=groups))
    if len(test) < 2:
        raise ValueError("Для R2 требуется минимум два объекта в тестовой выборке.")
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


def save_pipeline(
    model: Pipeline, path: Path, X_test: pd.DataFrame, predictions: np.ndarray
) -> None:
    """Проверяем файл перед заменой предыдущей модели."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary_path = Path(folder) / path.name
        with temporary_path.open("wb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)

        with temporary_path.open("rb") as file:
            restored = pickle.load(file)
        np.testing.assert_allclose(
            restored.predict(X_test), predictions, rtol=1e-10, atol=1e-10
        )
        temporary_path.replace(path)


def main() -> None:
    path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    try:
        source = read_s3_csv(S3_BUCKET, S3_KEY)
    except ClientError as error:
        raise SystemExit(f"Ошибка S3: {error.response['Error']['Code']}") from None
    except BotoCoreError as error:
        raise SystemExit(f"Ошибка S3: {type(error).__name__}") from None

    X_train, X_test, y_train, y_test = split_data(source)
    print(f"Train: {len(X_train)}, test: {len(X_test)}")

    model = build_pipeline(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, predictions):.3f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.3f}")
    print(f"R2: {r2_score(y_test, predictions):.3f}")

    save_pipeline(model, path, X_test, predictions)
    print(f"Модель сохранена: {path}")


if __name__ == "__main__":
    main()
