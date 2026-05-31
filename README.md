# ML Fraud Detection Service

**Домашнее задание по MLOps №1**

Сервис для автоматического обнаружения мошеннических транзакций в режиме батчевого скоринга. Используются датасеты соревнования:\
https://www.kaggle.com/competitions/teta-ml-1-2025

## Что реализовано

- Сервис запускается в Docker и выполняет CPU inference.
- В сервис включена предобученная CatBoost модель `models/my_catboost.cbm`.
- Загрузка файла для скоринга из монтированной директории `./input`.
- Выгрузка результатов в монтированную директорию `./output`.
  - CSV-файл с предсказаниями в формате `sample_submission.csv`.
  - JSON-файл с top-5 feature importances используемой модели.
  - PNG-файл с графиком плотности распределения predicted scores по загруженному датасету.
  - Общий timestamp для CSV, JSON и PNG файлов, созданных в рамках одного скоринга.

## Этапы ML pipeline

Этапы пайплайна вынесены в отдельные скрипты:

```text
src/loader.py              # Загрузка входного файла
src/preprocessing.py       # Preprocessing данных
src/scorer.py              # Скоринг обработанного датасета
src/exporter.py            # Выгрузка результатов
src/feature_importance.py  # Расчет top-5 feature importances
src/plot_score_density.py  # Построение графика распределения scores
```

Основной сервис с обработчиком файлов находится в `app/app.py`.

## Архитектура решения

```text
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
├── app/
│   └── app.py
├── models/
│   └── my_catboost.cbm
├── src/
│   ├── loader.py
│   ├── preprocessing.py
│   ├── scorer.py
│   ├── exporter.py
│   ├── feature_importance.py
│   └── plot_score_density.py
├── train_data/
│   └── train.csv
├── input/
└── output/
```

## Быстрый старт

1. Скачайте файл `train.csv` из соревнования и разместите в директории `./train_data`.

2. Соберите Docker image:

```bash
docker build -t fraud_detector .
```

3. Запустите контейнер с монтированием директорий:

```bash
docker run -it --rm \
  --name fraud_detector_service \
  -v ./input:/app/input \
  -v ./output:/app/output \
  fraud_detector
```

4. После запуска сервиса и появления в логах сообщения `File observer started` можно приступать к скорингу:
- разместите `test.csv` в `./input`;
- после обработки результаты появятся в `./output`.


## Результаты

После обработки файла в `./output` формируются:

```text
predictions_<timestamp>_<source>.csv
feature_importances_top_5_<timestamp>_<source>.json
score_density_<timestamp>_<source>.png
```

CSV-файл имеет формат `sample_submission.csv`:

```csv
index,prediction
0,0
1,0
2,1
```

JSON-файл содержит top-5 feature importances, где key - название feature, value - значение feature importance.

PNG-файл содержит график плотности распределения predicted scores модели.