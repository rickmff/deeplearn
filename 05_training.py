from pathlib import Path

import numpy as np

WEIGHTS_FILE = Path(__file__).with_name("weights.npz")

# Sigmoid function & derivative (x is already the sigmoid output)
def sigmoid(x): return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x): return x * (1 - x)

# Training data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])  # XOR problem

# XOR is not linearly separable, so a single layer cannot learn it.
# Same architecture as 03_neural_network.py: 2 inputs → 3 hidden → 1 output
np.random.seed(42)
weights1 = np.random.randn(2, 3)
weights2 = np.random.randn(3, 1)
bias1 = np.zeros(3)
bias2 = np.zeros(1)
lr = 1.0  # Learning rate
epochs = 10000

# Training loop
for epoch in range(epochs):
    # Forward pass
    hidden = sigmoid(np.dot(X, weights1) + bias1)
    output = sigmoid(np.dot(hidden, weights2) + bias2)

    # Compute loss (MSE)
    loss = np.mean((y - output) ** 2)

    # Backpropagation (chain rule, from the output back to the input)
    output_delta = 2 * (output - y) / len(X) * sigmoid_derivative(output)
    hidden_delta = np.dot(output_delta, weights2.T) * sigmoid_derivative(hidden)

    # Gradient descent
    weights2 -= lr * np.dot(hidden.T, output_delta)
    bias2 -= lr * np.sum(output_delta, axis=0)
    weights1 -= lr * np.dot(X.T, hidden_delta)
    bias1 -= lr * np.sum(hidden_delta, axis=0)

    # Print loss every 1000 epochs
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

# Evaluate with the final weights
hidden = sigmoid(np.dot(X, weights1) + bias1)
output = sigmoid(np.dot(hidden, weights2) + bias2)
print(f"Final Loss: {np.mean((y - output) ** 2):.6f}")

# Save the trained weights for 06_prediction.py
np.savez(WEIGHTS_FILE, weights1=weights1, weights2=weights2, bias1=bias1, bias2=bias2)
print(f"Saved weights to {WEIGHTS_FILE.name}")
