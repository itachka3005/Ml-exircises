# Credit Card Fraud Detection

Модель машинного обучения для классификации транзакций по кредитной карте
на **fraud** (мошенническая) / **normal** (обычная).

## Датасет

Ожидается CSV-файл с колонками `Time`, `V1`–`V28`, `Amount`, `Class` (0 = normal, 1 = fraud),
положенный рядом с ноутбуком. Имя файла задаётся переменной `DATA_PATH` в ноутбуке —
поменяйте её под ваш файл (например, на имя, указанное в задании).

Датасет не входит в репозиторий (см. `.gitignore`) — положите его локально рядом с
`Credit_Card_Fraud_Detection.ipynb` перед запуском.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

```bash
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

## Pipeline

1. **EDA** — размер данных, missing values, дубликаты, распределение классов, корреляции.
2. **Preprocessing** — удаление дубликатов, масштабирование `Time`/`Amount`.
3. **Train/Test Split** — стратифицированный сплит 80/20.
4. **Class Imbalance** — SMOTE, применённый только к train-выборке.
5. **Models** — Logistic Regression, Random Forest, XGBoost (сравнение по F1).
6. **Evaluation** — Confusion Matrix, Precision, Recall, F1-score для лучшей модели.
7. **Model Analysis** — интерпретация метрик применительно к задаче fraud detection.

## Структура репозитория

```
.
├── Credit_Card_Fraud_Detection.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```
