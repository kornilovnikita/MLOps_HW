# MLOps_HW

Корнилов Никита Александрович, 2 курс МАНБД

Модель прогнозирует цену жилья `price` по данным Inside Airbnb.

## Данные и оценка

Объект `s3://mlops26-course-bucket/prepared/train.csv` находится в Yandex Object Storage.

В модель входят семь числовых и три категориальных признака.

На тестовой выборке сравниваем случайный лес и медианный прогноз по MAE, RMSE и R2.

## Структура проекта

| Файл | Назначение |
| --- | --- |
| `01_read_data.ipynb` | Дополнительная проверка чтения и схемы CSV |
| `01_training.ipynb` | Загрузка из S3, обучение и оценка регрессии |
| `02_pipeline.ipynb` | Сохранение Pipeline и проверка прогнозов после загрузки |
| `03_mlflow.ipynb` | Сравнение двух запусков случайного леса |
| `src/mlops/data.py` | Чтение CSV из S3 и команда для проверки схемы |
| `src/mlops/pipeline.py` | Подготовка признаков и модель |
| `src/mlops/train.py` | Обучение и сохранение модели |
| `src/mlops/api.py` | Прием запроса и прогноз цены |
| `docker/train/Dockerfile` | Образ для обучения |
| `docker/api/Dockerfile` | Образ FastAPI |
| `docker/api/Dockerfile.dockerignore` | Файлы для сборки API |
| `compose.yaml` | Сервисы train и api, общий том models |
| `examples/listing.json` | Пример запроса |
| `tests/` | Тесты данных, Pipeline и API |
| `.github/workflows/tests.yml` | Запуск pytest в GitHub Actions |
| `app.py` | Сравнение прогнозов в Streamlit |
| `examples/base.csv`, `examples/new.csv` | Две выборки прогнозов |
| `src/mlops/__init__.py` | Пакет `mlops` |
| `pyproject.toml` | Зависимости проекта, API и ноутбуков |
| `.gitignore` | Исключения для Git |
| `.dockerignore` | Файлы для сборки образа обучения |

### Windows, PowerShell 7

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.\.venv\Scripts\python.exe -m mlops.data --help
```

### Bash

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebook]"
```

### PowerShell 7

```powershell
$env:AWS_ACCESS_KEY_ID = Read-Host 'S3 access key ID' -MaskInput
$env:AWS_SECRET_ACCESS_KEY = Read-Host 'S3 secret access key' -MaskInput
```

### Bash

```bash
read -r -s -p 'S3 access key ID: ' AWS_ACCESS_KEY_ID
echo
read -r -s -p 'S3 secret access key: ' AWS_SECRET_ACCESS_KEY
echo
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
```

По умолчанию используются `https://storage.yandexcloud.net` и `ru-central1`. Параметры можно изменить через `S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`, `S3_BUCKET` и `S3_KEY`.

## Локальный запуск

### PowerShell 7

```powershell
.\.venv\Scripts\python.exe -m mlops.data
.\.venv\Scripts\python.exe -m jupyterlab 01_training.ipynb
```

### Bash

```bash
python -m mlops.data
python -m jupyterlab 01_training.ipynb
```

## Docker Batch

```bash
docker compose up --build --exit-code-from train train
```

## Docker Compose

```bash
docker compose up --build
```
После запуска API выполните запрос во втором терминале из корня проекта.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -InFile ./examples/listing.json
```

### Bash

```bash
curl -sS http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@examples/listing.json"
```

## MLflow

Откройте корень проекта, активируйте `.venv` и задайте ключи S3.

```bash
python -m pip install -e ".[notebook,tracking]"
python -m jupyterlab 03_mlflow.ipynb
```

Ноутбук сравнит два значения `min_samples_leaf` на одной тестовой выборке.

## Тесты

```bash
python -m pip install -e ".[api,test]"
pytest
```

## CI

GitHub Actions запускает `pytest` при `push` и `pull_request`.

## Streamlit

```bash
python -m pip install -e ".[dashboard]"
streamlit run app.py
```

Приложение сравнивает прогнозы цен на жилье.