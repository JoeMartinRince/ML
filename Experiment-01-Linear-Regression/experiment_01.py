"""Experiment 1: Linear Regression using Gradient Descent and Normal Equation."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load California Housing data. Use average rooms to predict house value.
data = fetch_california_housing()
X = data.data[:, [data.feature_names.index("AveRooms")]]
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Add a column of ones to calculate the intercept.
X_train_b = np.c_[np.ones((len(X_train), 1)), X_train]
X_test_b = np.c_[np.ones((len(X_test), 1)), X_test]

# Method 1: Gradient Descent.
theta = np.zeros(X_train_b.shape[1])
learning_rate = 0.01
epochs = 1000

for _ in range(epochs):
    predictions = X_train_b @ theta
    gradient = (2 / len(y_train)) * X_train_b.T @ (predictions - y_train)
    theta -= learning_rate * gradient

gd_predictions = X_test_b @ theta

# Method 2: Normal Equation.
theta_ne = np.linalg.pinv(X_train_b.T @ X_train_b) @ X_train_b.T @ y_train
ne_predictions = X_test_b @ theta_ne

for name, pred in [
    ("Gradient Descent", gd_predictions),
    ("Normal Equation", ne_predictions),
]:
    print(f"\n{name}")
    print("MSE:", mean_squared_error(y_test, pred))
    print("R2:", r2_score(y_test, pred))

plt.scatter(X_test, y_test, alpha=0.3, label="Actual")
order = np.argsort(X_test[:, 0])
plt.plot(X_test[order], gd_predictions[order], color="red", label="Gradient Descent")
plt.plot(
    X_test[order], ne_predictions[order],
    color="green", linestyle="--", label="Normal Equation"
)
plt.xlabel("Average Rooms")
plt.ylabel("House Value")
plt.title("Linear Regression")
plt.legend()
plt.show()
