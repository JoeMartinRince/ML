"""Experiment 5: KNN classification on Fashion-MNIST."""
import time
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

data = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
X, y = data.data, data.target.astype(int)

# Use a smaller stratified subset to keep the run manageable.
X, _, y, _ = train_test_split(
    X, y, train_size=12000, stratify=y, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=2000, stratify=y, random_state=42
)

X_train = X_train / 255.0
X_test = X_test / 255.0

k_values = [1, 3, 5, 7, 9, 15]
results = {}

for k in k_values:
    model = KNeighborsClassifier(
        n_neighbors=k, metric="euclidean", n_jobs=-1
    )
    model.fit(X_train, y_train)

    start = time.time()
    pred = model.predict(X_test)
    elapsed = time.time() - start

    acc = accuracy_score(y_test, pred)
    results[k] = (acc, elapsed, pred)
    print(
        f"K={k}, Accuracy={acc:.4f}, "
        f"Prediction time={elapsed:.2f}s"
    )

best_k = max(results, key=lambda value: results[value][0])
print("\nBest K:", best_k)
print(classification_report(y_test, results[best_k][2]))

plt.plot(k_values, [results[k][0] for k in k_values], marker="o")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy Comparison")
plt.grid()
plt.show()

plt.plot(k_values, [results[k][1] for k in k_values], marker="o")
plt.xlabel("K")
plt.ylabel("Prediction time (seconds)")
plt.title("KNN Prediction Time")
plt.grid()
plt.show()
