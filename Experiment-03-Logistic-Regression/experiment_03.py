"""Experiment 3: Logistic Regression – MLE, MAP with L1 and L2."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "MLE": LogisticRegression(penalty=None, max_iter=5000),
    "MAP L2": LogisticRegression(penalty="l2", max_iter=5000),
    "MAP L1": LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=5000
    ),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    scores = [
        accuracy_score(y_test, pred),
        precision_score(y_test, pred),
        recall_score(y_test, pred),
        f1_score(y_test, pred),
    ]

    print(f"\n{name}")
    print("Accuracy, Precision, Recall, F1:", scores)
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Zero coefficients:", np.sum(model.coef_[0] == 0))
    results.append([name] + scores)

df = pd.DataFrame(
    results, columns=["Model", "Accuracy", "Precision", "Recall", "F1"]
)
print("\nModel comparison\n", df)
df.set_index("Model").plot(kind="bar")
plt.title("Logistic Regression Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
