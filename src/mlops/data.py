"""Load the course dataset from S3 or from a local CSV."""

import argparse
import getpass
import os
import warnings
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    NoCredentialsError,
    PartialCredentialsError,
)

S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/train.csv")
_ID_DTYPES = {"listing_id": "string", "id": "string"}


def _get_object(bucket: str, key: str, **credentials: str):
    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "ru-central1"),
        **credentials,
    )
    return client.get_object(Bucket=bucket, Key=key)


def read_s3_csv(bucket: str, key: str, *, interactive: bool = False) -> pd.DataFrame:
    """Запрашивает ключи только при интерактивном запуске."""
    try:
        response = _get_object(bucket, key)
    except (NoCredentialsError, PartialCredentialsError):
        if not interactive:
            raise
        access_key = getpass.getpass("S3 access key ID: ").strip()
        secret_key = getpass.getpass("S3 secret access key: ").strip()
        if not access_key or not secret_key:
            raise ValueError("Введите оба ключа S3.") from None
        response = _get_object(
            bucket, key, aws_access_key_id=access_key, aws_secret_access_key=secret_key
        )

    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype=_ID_DTYPES)


def read_data(
    bucket: str, key: str, local_path: str | Path | None = None
) -> pd.DataFrame:
    """Use the local CSV only if the S3 request or stream fails."""
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        warnings.warn(
            f"S3 read failed ({type(error).__name__}); using {local_path}.",
            stacklevel=2,
        )
    return pd.read_csv(local_path, dtype=_ID_DTYPES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the dataset shape and schema.")
    parser.add_argument("--bucket", default=S3_BUCKET, help="S3 bucket name")
    parser.add_argument("--key", default=S3_KEY, help="S3 object key")
    parser.add_argument("--local-path", type=Path, help="Local CSV to use if S3 fails")
    args = parser.parse_args()

    try:
        frame = read_data(args.bucket, args.key, args.local_path)
    except ClientError as error:
        parser.exit(1, f"S3 read failed: {error.response['Error']['Code']}\n")
    except BotoCoreError as error:
        parser.exit(1, f"S3 read failed: {type(error).__name__}\n")
    except OSError as error:
        parser.exit(1, f"CSV read failed: {type(error).__name__}\n")

    print(f"Rows: {frame.shape[0]}, columns: {frame.shape[1]}")
    print(frame.dtypes.to_string())


if __name__ == "__main__":
    main()
