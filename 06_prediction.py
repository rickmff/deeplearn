from pathlib import Path

import numpy as np

WEIGHTS_FILE = Path(__file__).with_name("weights.npz")

# Sigmoid function
def sigmoid(x): return 1 / (1 + np.exp(-x))

# Load the weights trained by 05_training.py
if not WEIGHTS_FILE.exists():
    raise SystemExit("weights.npz not found. Run 05_training.py first.")

with np.load(WEIGHTS_FILE) as trained:
    weights1, weights2 = trained["weights1"], trained["weights2"]
    bias1, bias2 = trained["bias1"], trained["bias2"]

# XOR has only four possible inputs, so these are the same rows used in training
X_new = np.array([[1, 1], [0, 0], [0, 1], [1, 0]])

# Make predictions
hidden = sigmoid(np.dot(X_new, weights1) + bias1)
predictions = sigmoid(np.dot(hidden, weights2) + bias2)

for inputs, prediction in zip(X_new, predictions.ravel()):
    print(f"{inputs} -> {prediction:.3f} (class {int(prediction > 0.5)})")
