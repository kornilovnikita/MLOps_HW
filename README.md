# MLOps
Корнилов Никита Александрович, 2 курс МАНБД

Проект на данных Inside Airbnb. 
Сначала Python-модуль загружает обучающую выборку из Yandex Object Storage и выводит размер и схему.
Затем происходит обучение и сохранение sklearn Pipeline, запуск обучения и API в отдельных контейнерах и передача модели через общий том Docker Compose.

## Данные

CSV хранится по адресу `s3://mlops26-course-bucket/prepared/train.csv`. Размер: 5 724 строки и 13 столбцов.

## Структура

```text
.
├── .gitignore
├── 01_read_data.ipynb
├── 01_training.ipynb     
├── README.md
├── pyproject.toml         
└── src/
    └── mlops/
        ├── __init__.py
        └── data.py        
```

## Настройка S3

Ключи из переменных `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Нужен доступ `s3:GetObject` к объекту. 

```powershell
$env:AWS_ACCESS_KEY_ID = Read-Host 'S3 access key ID' -MaskInput
$env:AWS_SECRET_ACCESS_KEY = Read-Host 'S3 secret access key' -MaskInput
```
```bash
read -r -s -p 'S3 access key ID: ' AWS_ACCESS_KEY_ID; echo
read -r -s -p 'S3 secret access key: ' AWS_SECRET_ACCESS_KEY; echo
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
```

## Запуск

Команда чтения
```powershell
.\.venv\Scripts\python.exe -m mlops.data
```

```powershell
.\.venv\Scripts\python.exe -m mlops.data --local-path data/train.csv
```

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab 01_read_data.ipynb
```
