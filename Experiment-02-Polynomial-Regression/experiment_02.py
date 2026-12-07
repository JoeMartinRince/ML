"""Experiment 2: Linear and Polynomial Regression on Auto MPG."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Use local mpg.csv if available; otherwise download it.
url = "https://raw.githubusercontent.com/joegeorge022/ML-Lab/main/mpg.csv"
try:
    df = pd.read_csv("mpg.csv")
except FileNotFoundError:
    df = pd.read_csv(url)

df = df[["displacement", "mpg"]].dropna()
X = df[["displacement"]]
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {}
results = []

for degree in range(1, 6):
    poly = PolynomialFeatures(degree=degree)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    pred = model.predict(X_test_poly)

    models[degree] = (poly, model)
    mse = mean_squared_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    results.append([degree, mse, r2])
    print(f"Degree {degree}: MSE={mse:.3f}, R2={r2:.3f}")

x_line = pd.DataFrame({
    "displacement": np.linspace(X.min().iloc[0], X.max().iloc[0], 200)
})
plt.scatter(X_test["displacement"], y_test, alpha=0.5, label="Test data")

for degree, (poly, model) in models.items():
    plt.plot(
        x_line["displacement"],
        model.predict(poly.transform(x_line)),
        label=f"Degree {degree}"
    )

plt.xlabel("Displacement")
plt.ylabel("MPG")
plt.title("Polynomial Regression")
plt.legend()
plt.show()

result_df = pd.DataFrame(results, columns=["Degree", "MSE", "R2"])
result_df.set_index("Degree")[["MSE", "R2"]].plot(
    subplots=True, marker="o"
)
plt.tight_layout()
plt.show()
