"""Train AarogyaAI model on the Wisconsin Breast Cancer (Diagnostic) dataset.

Dataset: 569 fine-needle aspirate samples, 30 numeric nucleus features.
We use the 10 'mean' features for the app, train a Logistic Regression
pipeline (StandardScaler + LogisticRegression), evaluate on a held-out
test split, and save model.pkl + metrics.json.
This is an educational prototype only - NOT a medical diagnosis tool.
"""
import json, pickle
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    data = load_breast_cancer()
    X, y = data.data, data.target  # 0=malignant, 1=benign
    feature_names = list(data.feature_names[:10])  # mean features only
    X = X[:, :10]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    metrics = {
        "dataset": "sklearn Wisconsin Diagnostic Breast Cancer",
        "n_samples": int(len(y)), "n_features_used": 10,
        "feature_names": feature_names,
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1_score": round(float(f1_score(y_test, pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "class_names": ["malignant", "benign"],
        "benign_example": X[y == 1][0].round(3).tolist(),
        "malignant_example": X[y == 0][0].round(3).tolist(),
        "feature_ranges": {feature_names[i]: [round(float(X[:, i].min()), 3), round(float(X[:, i].max()), 3)] for i in range(10)},
    }
    # Presets for the UI: real dataset rows the trained model rates ~92%
    # confident, so demo screenshots show realistic (not 100%) probabilities.
    proba_all = model.predict_proba(X)
    def preset(cls):
        idx = [i for i in range(len(y)) if y[i] == cls]
        idx.sort(key=lambda i: abs(proba_all[i][cls] - 0.92))
        return X[idx[0]].round(3).tolist()
    metrics["benign_example"] = preset(1)
    metrics["malignant_example"] = preset(0)
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
