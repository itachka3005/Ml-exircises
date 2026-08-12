import pandas as pd
import joblib

scaler = joblib.load('scaler.joblib')
pca = joblib.load('pca.joblib')
kmeans = joblib.load('kmeans.joblib')

CLUSTER_NAMES = {
    0: "Молодые, доход ниже среднего, тратят активно",
    1: "Средний возраст, высокий доход, почти не тратят",
    2: "Старше, средний доход, умеренные траты",
    3: "Молодые, высокий доход, тратят много",
}

FEATURE_COLUMNS = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']


def predict_cluster(gender: str, age: int, income: int, spending_score: int) -> int:
    gender_encoded = 0 if gender.lower().startswith('m') else 1
    row = pd.DataFrame([[gender_encoded, age, income, spending_score]], columns=FEATURE_COLUMNS)
    scaled = scaler.transform(row)
    reduced = pca.transform(scaled)
    return int(kmeans.predict(reduced)[0])


def main():
    print("=== Customer Segmentation Predictor ===")
    gender = input("Пол (Male/Female): ").strip()
    age = int(input("Возраст: ").strip())
    income = int(input("Годовой доход (тыс. $): ").strip())
    spending_score = int(input("Spending Score (1-100): ").strip())

    cluster = predict_cluster(gender, age, income, spending_score)
    description = CLUSTER_NAMES.get(cluster, "Неизвестный сегмент")

    print(f"\nКластер: {cluster}")
    print(f"Описание сегмента: {description}")


if __name__ == "__main__":
    main()