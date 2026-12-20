from io import BytesIO
from unittest.mock import patch

import pandas as pd

from mlops.data import read_s3_csv
from mlops.pipeline import FEATURES
from mlops.train import split_data


@patch("mlops.data.boto3.client")
def test_read_s3_csv(client):
    body = BytesIO(b"listing_id,price\n001,120\n002,180\n")
    get_object = client.return_value.get_object
    get_object.return_value = {"Body": body}

    frame = read_s3_csv("test-bucket", "train.csv")

    get_object.assert_called_once_with(Bucket="test-bucket", Key="train.csv")
    assert frame["listing_id"].tolist() == ["001", "002"]
    assert frame["price"].tolist() == [120, 180]
    assert body.closed


def test_split_filters_invalid_rows_and_keeps_groups_separate(source):
    invalid = source.iloc[:2].copy()
    invalid.loc[0, "listing_id"] = " "
    invalid.loc[1, "price"] = None
    frame = pd.concat([source, invalid], ignore_index=True)

    X_train, X_test, y_train, y_test = split_data(frame)

    assert list(X_train.columns) == list(X_test.columns) == FEATURES
    assert set(X_train.index) | set(X_test.index) == set(source.index)
    train_ids = set(frame.loc[X_train.index, "listing_id"])
    test_ids = set(frame.loc[X_test.index, "listing_id"])
    assert train_ids.isdisjoint(test_ids)
    pd.testing.assert_series_equal(y_train, frame.loc[X_train.index, "price"])
    pd.testing.assert_series_equal(y_test, frame.loc[X_test.index, "price"])
