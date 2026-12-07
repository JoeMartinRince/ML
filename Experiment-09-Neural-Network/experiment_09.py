"""Experiment 9: MNIST MLP classification with different activations."""
import time
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

X, y = fetch_openml(
    "mnist_784", version=1, return_X_y=True, as_frame=False
)

# Use a smaller subset to keep the practical run manageable.
X = X[:20000].astype("float32") / 255.0
y = y[:20000].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

activations = ["logistic", "relu", "tanh"]
models, times, accuracies = {}, {}, {}

for activation in activations:
    model = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation=activation,
        solver="adam",
        max_iter=100,
        batch_size=128,
        random_state=42
    )

    start = time.time()
    model.fit(X_train, y_train)
    times[activation] = time.time() - start

    pred = model.predict(X_test)
    accuracies[activation] = accuracy_score(y_test, pred) * 100
    models[activation] = model

    print(
        f"\nActivation: {activation}\n"
        f"Training time: {times[activation]:.2f}s\n"
        f"Iterations: {model.n_iter_}\n"
        f"Accuracy: {accuracies[activation]:.2f}%"
    )

plt.bar(activations, [accuracies[a] for a in activations])
plt.xlabel("Activation function")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison")
plt.show()

plt.bar(activations, [times[a] for a in activations])
plt.xlabel("Activation function")
plt.ylabel("Training time (seconds)")
plt.title("Training Time Comparison")
plt.show()

for activation in activations:
    plt.plot(models[activation].loss_curve_, label=activation)

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid()
plt.show()
