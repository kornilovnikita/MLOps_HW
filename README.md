# MLOps_HW

Корнилов Никита Александрович, 2 курс МАНБД

Задача регрессии — предсказать цену `price` для объявления Inside Airbnb по координатам, району, типу жилья, вместимости и другим характеристикам. Проект читает данные из S3, обучает случайный лес и сравнивает его с медианным прогнозом.

## Данные и оценка

Объект `s3://mlops26-course-bucket/prepared/train.csv` находится в Yandex Object Storage.

В модель входят семь числовых и три категориальных признака.

Преобразования и случайный лес объединены в `sklearn.pipeline.Pipeline`. Ноутбук выводит MAE, RMSE и R2 для модели и базового прогноза на одних и тех же тестовых строках.

## Структура проекта

| Файл | Назначение |
| --- | --- |
| `01_read_data.ipynb` | Дополнительная проверка чтения и схемы CSV |
| `01_training.ipynb` | Загрузка из S3, обучение и оценка регрессии |
| `src/mlops/data.py` | Чтение CSV из S3 и команда для проверки схемы |
| `src/mlops/__init__.py` | Пакет `mlops` |
| `pyproject.toml` | Зависимости проекта и окружения для ноутбуков |
| `.gitignore` | Исключения для локальных настроек, данных и артефактов |

### Windows, PowerShell 7

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.\.venv\Scripts\python.exe -m mlops.data --help
```

## Доступ к S3

Передайте идентификатор ключа в `AWS_ACCESS_KEY_ID`, а секретный ключ в `AWS_SECRET_ACCESS_KEY`. Введите значения через скрытые поля терминала. Запускайте команды чтения и JupyterLab из этого же терминала.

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

По умолчанию используются `https://storage.yandexcloud.net` и `ru-central1`.

## Проверка доступа и обучение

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
