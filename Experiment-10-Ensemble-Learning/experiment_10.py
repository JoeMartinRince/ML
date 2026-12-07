"""Experiment 10: Bootstrap, cross-validation, bias-variance and ensembles."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1. Bootstrap sampling and out-of-bag (OOB) evaluation.
rng = np.random.default_rng(42)
n = len(X_train)
indices = np.arange(n)
bootstrap_accuracies = []

for _ in range(100):
    sample = rng.choice(indices, size=n, replace=True)
    oob = np.setdiff1d(indices, np.unique(sample))

    if len(oob) == 0:
        continue

    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train[sample], y_train[sample])
    pred = tree.predict(X_train[oob])
    bootstrap_accuracies.append(
        accuracy_score(y_train[oob], pred)
    )

print("Bootstrap OOB accuracy:", np.mean(bootstrap_accuracies))

# 2. Five-fold stratified cross-validation.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_accuracies = []

for train_idx, val_idx in cv.split(X_train, y_train):
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train[train_idx], y_train[train_idx])
    pred = tree.predict(X_train[val_idx])
    cv_accuracies.append(
        accuracy_score(y_train[val_idx], pred)
    )

print("5-fold CV accuracy:", np.mean(cv_accuracies))

# 3. Bias-variance demonstration using different tree depths.
depths = range(1, 11)
train_errors, val_errors = [], []

for depth in depths:
    fold_train_errors, fold_val_errors = [], []

    for train_idx, val_idx in cv.split(X_train, y_train):
        tree = DecisionTreeClassifier(
            max_depth=depth, random_state=42
        )
        tree.fit(X_train[train_idx], y_train[train_idx])

        train_pred = tree.predict(X_train[train_idx])
        val_pred = tree.predict(X_train[val_idx])

        fold_train_errors.append(
            1 - accuracy_score(y_train[train_idx], train_pred)
        )
        fold_val_errors.append(
            1 - accuracy_score(y_train[val_idx], val_pred)
        )

    train_errors.append(np.mean(fold_train_errors))
    val_errors.append(np.mean(fold_val_errors))

best_depth = int(np.argmin(val_errors)) + 1
print("Best tree depth:", best_depth)

plt.plot(list(depths), train_errors, marker="o", label="Training error")
plt.plot(list(depths), val_errors, marker="s", label="Validation error")
plt.xlabel("Tree depth")
plt.ylabel("Error")
plt.title("Bias-Variance Comparison")
plt.legend()
plt.show()

# 4. Compare a single tree, Bagging and AdaBoost.
models = {
    "Single Tree": DecisionTreeClassifier(random_state=42),
    "Bagging": BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=100,
        random_state=42
    ),
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=100,
        learning_rate=0.5,
        random_state=42
    ),
    "Selected Tree": DecisionTreeClassifier(
        max_depth=best_depth, random_state=42
    ),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    results.append([
        name,
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, average="macro", zero_division=0),
        recall_score(y_test, pred, average="macro", zero_division=0),
        f1_score(y_test, pred, average="macro", zero_division=0),
    ])

table = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1"]
)
print("\nModel comparison:\n", table)

table.plot(x="Model", kind="bar", figsize=(9, 5))
plt.title("Ensemble Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
