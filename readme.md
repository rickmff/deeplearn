# Neural Network Simulation with Python

This repository was created to practice the notes from [my studies](https://heather-carpenter-e0c.notion.site/Deep-Learning-1c22c1671f2880028bd0ec5ae4c7a4fe), based on the video [MIT Introduction to Deep Learning | 6.S191](https://youtu.be/alfdI7S6wCY).

## Overview
This project builds the fundamentals of deep learning step by step: from a single **neuron** and a small network that learns XOR, in **NumPy**, to a mini **transformer** in **PyTorch** that writes text and runs as an API.

| Step | Concept | File Name |
|------|---------|-----------|
| 1️⃣  | Neuron (Perceptron) Calculation | `01_neuron.py` |
| 2️⃣  | Activation Functions (Sigmoid, ReLU, Tanh) | `02_activation_functions.py` |
| 3️⃣  | Building a Simple Neural Network (Forward Pass) | `03_neural_network.py` |
| 4️⃣  | Loss Function & Backpropagation | `04_backpropagation.py` |
| 5️⃣  | Training the Neural Network (Gradient Descent) | `05_training.py` |
| 6️⃣  | Making Predictions with the Trained Network | `06_prediction.py` |
| 7️⃣  | Building a Transformer-based LLM | `07_simple_llm.py` |
| 8️⃣  | Training the LLM on a Real Book | `08_train_llm.py` |
| 9️⃣  | Generating Text | `09_use_llm.py` |
| 🔟  | Serving the Model as an API | `10_deploy_llm.py` |

## Requirements
```sh
pip install numpy matplotlib torch fastapi uvicorn
```

## Files & Descriptions

### 1️⃣ `01_neuron.py` – Simulating a Neuron
- Computes a single neuron: `output = step(weights · inputs + bias)`.
- Uses a **step function** as activation, like the original perceptron.

```sh
python 01_neuron.py
```

---

### 2️⃣ `02_activation_functions.py` – Activation Functions
- Defines **Sigmoid**, **ReLU** and **Tanh**.
- Plots the three curves with `matplotlib`.

```sh
python 02_activation_functions.py
```

---

### 3️⃣ `03_neural_network.py` – Forward Pass
- Defines a network with 2 inputs, 3 hidden neurons and 1 output.
- Runs one **forward pass** with random weights. There is no training yet.

```sh
python 03_neural_network.py
```

---

### 4️⃣ `04_backpropagation.py` – Loss & Gradient
- Computes the **mean squared error** for one prediction.
- Computes the **gradient** of that loss through the sigmoid.

```sh
python 04_backpropagation.py
```

---

### 5️⃣ `05_training.py` – Training on XOR
- Trains the same 2 → 3 → 1 architecture with **backpropagation** and **gradient descent**.
- XOR is not linearly separable, so the hidden layer is required.
- Saves the trained weights to `weights.npz`.

```sh
python 05_training.py
```

---

### 6️⃣ `06_prediction.py` – Using the Trained Network
- Loads `weights.npz`, so run `05_training.py` first.
- Prints the prediction for each XOR input.

```sh
python 06_prediction.py
```

---

### 7️⃣ `07_simple_llm.py` – A Mini Transformer
- Builds a small GPT-style model: embeddings, **causal self-attention**, MLP and residual connections.
- Writes the attention formula by hand: `softmax(Q · Kᵀ / √head_size) · V`.
- Uses a **character-level tokenizer**.
- The model is not trained yet. Its loss is close to a random guess, `ln(vocab_size)`.

```sh
python 07_simple_llm.py
```

---

### 8️⃣ `08_train_llm.py` – Training on *Dom Casmurro*
- Trains the transformer from step 7, with 835 thousand parameters, on the novel by Machado de Assis.
- Keeps the last 10% of the book for **validation**. The model never trains on it.
- Uses AdamW, learning rate warmup with cosine decay, and gradient clipping.
- Saves the version with the lowest validation loss to `llm.pt`.
- Uses the GPU (CUDA or Apple Silicon) when there is one. On a 2-core CPU, it takes about 9 minutes.

```sh
python 08_train_llm.py
```

| | Validation loss |
|---|---|
| Random guess | 4.595 |
| Trained model | 1.444 |

With 4000 steps, the training loss kept falling, but the validation loss went up from 1.46 to 1.67. The model was memorizing the book (**overfitting**), so the script stops at 2000 steps.

---

### 9️⃣ `09_use_llm.py` – Generating Text
- Loads `llm.pt`, so run `08_train_llm.py` first.
- Writes one character at a time, with **temperature** and **top-k** sampling.
- The model learns the look of Portuguese: words, accents and dialogue. It is too small to write text that makes sense.

```sh
python 09_use_llm.py "Capitu" --tokens 300 --temperature 0.8 --top-k 40
```

---

### 🔟 `10_deploy_llm.py` – Serving the Model as an API
- Serves the model with **FastAPI**, only on your own computer.
- Validates each request and limits the text length.
- Interactive documentation: http://127.0.0.1:8000/docs

```sh
python 10_deploy_llm.py
```

```sh
curl http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d '{"prompt": "Capitu"}'
```

---

## Data
`data/dom_casmurro.txt` is *Dom Casmurro* (1899), by Machado de Assis. The book is in the **public domain**. The text comes from the [NLTK Machado corpus](https://github.com/nltk/nltk_data). The header was removed and the line breaks were cleaned.
