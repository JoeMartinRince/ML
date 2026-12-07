"""Experiment 4: Multinomial and Bernoulli Naive Bayes text classification."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

train_data = fetch_20newsgroups(
    subset="train", remove=("headers", "footers", "quotes")
)
test_data = fetch_20newsgroups(
    subset="test", remove=("headers", "footers", "quotes")
)

X_train_text, y_train = train_data.data, train_data.target
X_test_text, y_test = test_data.data, test_data.target

# Multinomial Naive Bayes uses word counts.
vectorizer = CountVectorizer(stop_words="english", min_df=2)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

mnb = MultinomialNB()
mnb.fit(X_train, y_train)
pred_mnb = mnb.predict(X_test)

# Bernoulli Naive Bayes uses binary word presence or absence.
binary_vectorizer = CountVectorizer(
    stop_words="english", min_df=2, binary=True
)
X_train_binary = binary_vectorizer.fit_transform(X_train_text)
X_test_binary = binary_vectorizer.transform(X_test_text)

bnb = BernoulliNB()
bnb.fit(X_train_binary, y_train)
pred_bnb = bnb.predict(X_test_binary)

results = []
for name, pred in [
    ("MultinomialNB", pred_mnb),
    ("BernoulliNB", pred_bnb),
]:
    scores = [
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, average="weighted", zero_division=0),
        recall_score(y_test, pred, average="weighted", zero_division=0),
        f1_score(y_test, pred, average="weighted", zero_division=0),
    ]
    print(f"\n{name}: Accuracy, Precision, Recall, F1 =", scores)
    results.append([name] + scores)

df = pd.DataFrame(
    results, columns=["Model", "Accuracy", "Precision", "Recall", "F1"]
)
print("\nComparison\n", df)
df.set_index("Model").plot(kind="bar")
plt.title("Naive Bayes Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
