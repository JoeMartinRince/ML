"""Experiment 7: Binary and multiclass SVM on Iris."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X, y = iris.data, iris.target

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

# Binary classification: Setosa (0) versus the other two species.
y_binary = (y != 0).astype(int)
X_two = X[:, [2, 3]]  # Petal length and petal width.

X_train, X_test, y_train, y_test = train_test_split(
    X_two, y_binary, test_size=0.2, random_state=42,
    stratify=y_binary
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(kernel="linear", C=1.0)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nBinary SVM accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Plot decision boundary and support vectors.
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm")
ax = plt.gca()
xx, yy = np.meshgrid(
    np.linspace(*ax.get_xlim(), 200),
    np.linspace(*ax.get_ylim(), 200)
)
grid = np.c_[xx.ravel(), yy.ravel()]
z = model.decision_function(grid).reshape(xx.shape)

ax.contour(
    xx, yy, z, levels=[-1, 0, 1],
    linestyles=["--", "-", "--"]
)
plt.scatter(
    model.support_vectors_[:, 0],
    model.support_vectors_[:, 1],
    s=150, facecolors="none", edgecolors="black",
    label="Support vectors"
)
plt.xlabel("Petal length (scaled)")
plt.ylabel("Petal width (scaled)")
plt.title("Linear SVM Decision Boundary")
plt.legend()
plt.show()

# Multiclass classification with three kernels.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "Linear": SVC(kernel="linear"),
    "Polynomial": SVC(kernel="poly", degree=3),
    "RBF": SVC(kernel="rbf"),
}

results = {}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    results[name] = accuracy_score(y_test, pred)

    print(f"\n{name} kernel accuracy:", results[name])
    print(classification_report(
        y_test, pred, target_names=iris.target_names
    ))

plt.bar(results.keys(), results.values())
plt.xlabel("SVM Kernel")
plt.ylabel("Accuracy")
plt.title("SVM Kernel Comparison")
plt.show()
