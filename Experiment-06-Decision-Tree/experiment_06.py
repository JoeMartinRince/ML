"""Experiment 6: Customer segmentation with an entropy Decision Tree."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# Keep Online Retail.xlsx in the same folder from which this script is run.
df = pd.read_excel("Online Retail.xlsx")
df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# Create one row per customer.
customers = df.groupby("CustomerID").agg(
    TotalSpend=("TotalAmount", "sum"),
    TotalQuantity=("Quantity", "sum"),
    Transactions=("InvoiceNo", "nunique"),
    Products=("StockCode", "nunique"),
).reset_index()

customers["Segment"] = pd.qcut(
    customers["TotalSpend"],
    q=3,
    labels=["Low", "Medium", "High"]
)

X = customers[["TotalQuantity", "Transactions", "Products"]]
y = customers["Segment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(
    criterion="entropy", max_depth=4, random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification report:\n", classification_report(y_test, pred))

plt.figure(figsize=(16, 8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=[str(c) for c in model.classes_],
    filled=True,
    rounded=True
)
plt.title("Decision Tree")
plt.show()

pd.Series(
    model.feature_importances_, index=X.columns
).sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()
