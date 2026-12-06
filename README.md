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
├── README.md
├── pyproject.toml         
└── src/
    └── mlops/
        ├── __init__.py
        └── data.py        
```
