"""
Run this script once to train and save the model:
    python train_model.py

Place diamonds.csv in the data/ folder before running.
"""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "diamonds.csv")
MODEL_PATH = os.path.join("model", "diamond_model.pkl")

NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL_FEATURES = ["cut", "color", "clarity"]


def price_to_category(price):
    if price < 2000:
        return "Cheap"
    elif price < 6000:
        return "Medium"
    return "Expensive"


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'.\n"
            "Download diamonds.csv and place it in the data/ folder."
        )

    df = pd.read_csv(DATA_PATH)
    df["category"] = df["price"].apply(price_to_category)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train, y_train)

    from sklearn.metrics import accuracy_score
    preds = pipeline.predict(X_test)
    print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
