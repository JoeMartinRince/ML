# Machine Learning Lab – 10 Experiments

Ten concise Python practicals covering regression, classification, clustering, neural networks and ensemble learning.

| No. | Experiment | Main concepts |
|---|---|---|
| 01 | Linear Regression | Gradient Descent and Normal Equation |
| 02 | Polynomial Regression | Polynomial features and regression metrics |
| 03 | Logistic Regression | MLE, MAP, L1 and L2 regularization |
| 04 | Naive Bayes | Multinomial and Bernoulli Naive Bayes |
| 05 | KNN | Choosing K and evaluating neighbours |
| 06 | Decision Tree | Entropy and customer segmentation |
| 07 | SVM | Linear, polynomial and RBF kernels |
| 08 | Clustering | K-Means and hierarchical clustering |
| 09 | Neural Network | MLP and activation functions |
| 10 | Ensemble Learning | Bootstrap, cross-validation, bagging, boosting and bias-variance |

## Setup

Use Python 3.10 or later:

```bash
pip install -r requirements.txt
```

Run a script from the extracted folder, for example:

```bash
python Experiment-01-Linear-Regression/experiment_01.py
```

## Dataset notes

- Experiments 1, 3, 7 and 10 use datasets from scikit-learn.
- Experiment 2 uses `mpg.csv` if present in this folder; otherwise it downloads the CSV from the source repository.
- Experiment 4 downloads the 20 Newsgroups dataset on first run.
- Experiments 5 and 9 download Fashion-MNIST and MNIST through OpenML on first run.
- Experiment 6 requires `Online Retail.xlsx` in this folder.
- Experiment 8 requires `Mall_Customers.csv` in this folder.

Internet access may be needed for downloading datasets. Experiments 6 and 8 need their local dataset files.

**Note:** These are simplified educational implementations for lab practice. Understand the preprocessing, model training and evaluation steps before your practical exam.
