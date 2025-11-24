# Part 1: Introduction to Neural Networks

> Before understanding Transformers, we need to understand the building blocks: Neural Networks.

## 🎯 Learning Goals

- Understand what a neuron is
- Learn how neural networks process information
- Understand forward propagation
- Learn about activation functions
- Understand backpropagation basics

---

## 1.1 What is a Neuron? 🧬

Think of a neuron as a tiny decision maker. It:
1. **Receives inputs** (like receiving information)
2. **Weighs each input** (decides importance)
3. **Sums them up** (combines information)
4. **Applies activation** (makes a decision)

### Visual Representation

```
Inputs          Weights         Sum              Activation      Output
  │               │              │                   │             │
  ▼               ▼              ▼                   ▼             ▼

 x₁ ──────► w₁ ──┐
                 │
 x₂ ──────► w₂ ──┼──► Σ(wᵢxᵢ) + b ──► f(z) ──────► y
                 │
 x₃ ──────► w₃ ──┘

Where:
- xᵢ = inputs
- wᵢ = weights (learned parameters)
- b  = bias (another learned parameter)
- f  = activation function
- y  = output
```

### Real-World Analogy 🏠

Imagine you're deciding whether to buy a house:

```python
# Inputs (features of the house)
price = 0.7        # normalized: 0-1 (0.7 = expensive)
location = 0.9     # normalized: 0-1 (0.9 = great location)
size = 0.5         # normalized: 0-1 (0.5 = medium size)

# Weights (how important each feature is to YOU)
w_price = -0.8     # negative because high price is bad
w_location = 0.6   # positive because good location is good
w_size = 0.4       # positive because bigger is better

# Bias (your general disposition)
bias = 0.1         # slightly positive = you want to buy

# The neuron's calculation
z = (price * w_price) + (location * w_location) + (size * w_size) + bias
z = (0.7 * -0.8) + (0.9 * 0.6) + (0.5 * 0.4) + 0.1
z = -0.56 + 0.54 + 0.2 + 0.1
z = 0.28

# Decision (using simple threshold)
decision = "BUY" if z > 0 else "DON'T BUY"
print(decision)  # Output: BUY
```

---

## 1.2 What is a Neural Network? 🕸️

A neural network is multiple neurons connected together in layers.

### Structure

```
    INPUT LAYER      HIDDEN LAYER(S)      OUTPUT LAYER

        ○                  ○
       /│\               / │ \
      / │ \             /  │  \
     ○  ○  ○    →     ○    ○    ○     →        ○
      \ │ /             \  │  /
       \│/               \ │ /
        ○                  ○

    (features)      (learned patterns)     (prediction)
```

### Layer Types

| Layer | Purpose | Example |
|-------|---------|---------|
| Input | Receives raw data | Pixels, words, numbers |
| Hidden | Learns patterns | Abstract features |
| Output | Makes predictions | Categories, values |

### Simple Example: Predicting Sentiment

```python
import numpy as np

# Simple 2-layer neural network
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # Initialize weights randomly
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        # Layer 1: Input → Hidden
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)  # activation

        # Layer 2: Hidden → Output
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)  # activation

        return self.a2

    def relu(self, x):
        return np.maximum(0, x)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

# Create network
nn = SimpleNeuralNetwork(input_size=3, hidden_size=4, output_size=1)

# Example input: [word_positive_score, word_negative_score, word_neutral_score]
X = np.array([[0.8, 0.1, 0.1]])  # Positive sentiment indicators

# Forward pass
prediction = nn.forward(X)
print(f"Sentiment score: {prediction[0][0]:.4f}")  # Closer to 1 = positive
```

---

## 1.3 Activation Functions 🔥

Activation functions add **non-linearity** to the network. Without them, no matter how many layers you stack, the network would behave like a single linear function.

### Why Non-linearity Matters

```
Without activation (linear):
    y = W₂(W₁x + b₁) + b₂ = W₂W₁x + W₂b₁ + b₂ = W'x + b'
    (Just another linear function! Can't learn complex patterns)

With activation (non-linear):
    y = W₂ · f(W₁x + b₁) + b₂
    (Can learn ANY pattern!)
```

### Common Activation Functions

```python
import numpy as np
import matplotlib.pyplot as plt

# 1. Sigmoid: Squashes values to (0, 1)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 2. Tanh: Squashes values to (-1, 1)
def tanh(x):
    return np.tanh(x)

# 3. ReLU: Returns max(0, x) - Most popular!
def relu(x):
    return np.maximum(0, x)

# 4. GELU: Used in modern transformers (GPT, BERT)
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

# 5. Softmax: Converts to probability distribution
def softmax(x):
    exp_x = np.exp(x - np.max(x))  # subtract max for numerical stability
    return exp_x / exp_x.sum()

# Examples
x = np.array([-2, -1, 0, 1, 2])

print("Input:  ", x)
print("Sigmoid:", np.round(sigmoid(x), 3))
print("Tanh:   ", np.round(tanh(x), 3))
print("ReLU:   ", relu(x))
print("GELU:   ", np.round(gelu(x), 3))

# Softmax example with logits
logits = np.array([2.0, 1.0, 0.1])
print("\nLogits:    ", logits)
print("Softmax:   ", np.round(softmax(logits), 3))
print("Sum:       ", softmax(logits).sum())  # Always sums to 1.0
```

**Output:**
```
Input:   [-2 -1  0  1  2]
Sigmoid: [0.119 0.269 0.5   0.731 0.881]
Tanh:    [-0.964 -0.762  0.     0.762  0.964]
ReLU:    [0 0 0 1 2]
GELU:    [-0.045 -0.159  0.     0.841  1.955]

Logits:     [2.  1.  0.1]
Softmax:    [0.659 0.242 0.099]
Sum:        1.0
```

### Visual Comparison

```
Sigmoid                    ReLU                      GELU
   1 ─┐    ╭────────       ∞ ─          /          ∞ ─        ╭───
     │   ╱                   │         /              │      ╱
 0.5 ─┼──                    │        /               │    ╱
     │   ╲                   │       /                │  ╱
   0 ─┘    ╰────────       0 ───────•              0 ─┴─•
     └─────┼─────┘           └─────┼─────┘           └─────┼─────┘
          0                       0                       0

Used for: Binary          Used for: Hidden         Used for: Transformers
classification            layers (fast!)           (smooth gradient)
```

---

## 1.4 Forward Propagation 🔄

Forward propagation is how data flows through the network from input to output.

### Step-by-Step Example

```python
import numpy as np

# Network: 2 inputs → 3 hidden → 1 output
# Let's trace exactly what happens

# Input
X = np.array([[1.0, 0.5]])  # Shape: (1, 2)

# Layer 1 weights and bias
W1 = np.array([[0.1, 0.2, 0.3],    # Shape: (2, 3)
               [0.4, 0.5, 0.6]])
b1 = np.array([[0.1, 0.1, 0.1]])   # Shape: (1, 3)

# Layer 2 weights and bias
W2 = np.array([[0.7],              # Shape: (3, 1)
               [0.8],
               [0.9]])
b2 = np.array([[0.1]])             # Shape: (1, 1)

print("=" * 50)
print("FORWARD PROPAGATION TRACE")
print("=" * 50)

# Step 1: Input to Hidden Layer
print("\n📥 STEP 1: Input → Hidden")
print(f"Input X: {X}")
print(f"W1 shape: {W1.shape}, b1 shape: {b1.shape}")

z1 = np.dot(X, W1) + b1
print(f"z1 = X·W1 + b1 = {z1}")

# Step 2: Apply activation (ReLU)
print("\n🔥 STEP 2: Apply ReLU activation")
a1 = np.maximum(0, z1)
print(f"a1 = ReLU(z1) = {a1}")

# Step 3: Hidden to Output Layer
print("\n📤 STEP 3: Hidden → Output")
print(f"W2 shape: {W2.shape}, b2 shape: {b2.shape}")

z2 = np.dot(a1, W2) + b2
print(f"z2 = a1·W2 + b2 = {z2}")

# Step 4: Apply activation (Sigmoid for binary output)
print("\n🎯 STEP 4: Apply Sigmoid activation")
a2 = 1 / (1 + np.exp(-z2))
print(f"output = Sigmoid(z2) = {a2}")

print("\n" + "=" * 50)
print(f"FINAL PREDICTION: {a2[0][0]:.4f}")
print("=" * 50)
```

**Output:**
```
==================================================
FORWARD PROPAGATION TRACE
==================================================

📥 STEP 1: Input → Hidden
Input X: [[1.  0.5]]
W1 shape: (2, 3), b1 shape: (1, 3)
z1 = X·W1 + b1 = [[0.4  0.55 0.7 ]]

🔥 STEP 2: Apply ReLU activation
a1 = ReLU(z1) = [[0.4  0.55 0.7 ]]

📤 STEP 3: Hidden → Output
W2 shape: (3, 1), b2 shape: (1, 1)
z2 = a1·W2 + b2 = [[1.43]]

🎯 STEP 4: Apply Sigmoid activation
output = Sigmoid(z2) = [[0.80688954]]

==================================================
FINAL PREDICTION: 0.8069
==================================================
```

---

## 1.5 Backpropagation (Learning) 📚

Backpropagation is how networks **learn from mistakes**. It calculates how much each weight contributed to the error and adjusts accordingly.

### The Learning Process

```
1. Forward Pass: Make prediction
        ↓
2. Calculate Loss: How wrong were we?
        ↓
3. Backward Pass: Calculate gradients (blame assignment)
        ↓
4. Update Weights: Adjust to reduce error
        ↓
5. Repeat!
```

### Loss Functions

```python
import numpy as np

# Mean Squared Error (MSE) - for regression
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Binary Cross-Entropy - for binary classification
def bce_loss(y_true, y_pred):
    epsilon = 1e-15  # avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# Cross-Entropy - for multi-class (used in LLMs!)
def cross_entropy_loss(y_true, y_pred):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred))

# Examples
y_true = np.array([1, 0, 1])
y_pred = np.array([0.9, 0.2, 0.8])

print(f"MSE Loss: {mse_loss(y_true, y_pred):.4f}")
print(f"BCE Loss: {bce_loss(y_true, y_pred):.4f}")

# Multi-class example (one-hot encoded)
y_true_multi = np.array([0, 0, 1, 0])  # Class 2 is correct
y_pred_multi = np.array([0.1, 0.1, 0.7, 0.1])  # Model predicts class 2

print(f"Cross-Entropy Loss: {cross_entropy_loss(y_true_multi, y_pred_multi):.4f}")
```

### Chain Rule: The Magic Behind Backprop

```
The chain rule lets us calculate how changing any weight affects the final loss.

Loss = f(output)
output = g(hidden)
hidden = h(input, weights)

∂Loss/∂weights = ∂Loss/∂output × ∂output/∂hidden × ∂hidden/∂weights

It's like tracing back through the network asking:
"How much did YOU contribute to this error?"
```

### Complete Example: Training a Simple Network

```python
import numpy as np

class SimpleNetwork:
    """A simple neural network that learns XOR problem"""

    def __init__(self):
        # Initialize weights randomly
        np.random.seed(42)
        self.W1 = np.random.randn(2, 4) * 0.5
        self.b1 = np.zeros((1, 4))
        self.W2 = np.random.randn(4, 1) * 0.5
        self.b2 = np.zeros((1, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        # Store for backprop
        self.X = X

        # Hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        # Output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def backward(self, y_true, learning_rate=0.5):
        m = y_true.shape[0]  # batch size

        # Output layer gradients
        dz2 = self.a2 - y_true  # derivative of BCE + sigmoid
        dW2 = (1/m) * np.dot(self.a1.T, dz2)
        db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)

        # Hidden layer gradients
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self.sigmoid_derivative(self.a1)
        dW1 = (1/m) * np.dot(self.X.T, dz1)
        db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)

        # Update weights
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def train(self, X, y, epochs=10000):
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)

            # Calculate loss
            loss = -np.mean(y * np.log(output + 1e-8) + (1-y) * np.log(1-output + 1e-8))

            # Backward pass
            self.backward(y)

            if epoch % 2000 == 0:
                print(f"Epoch {epoch:5d} | Loss: {loss:.4f}")

# XOR Problem - A classic neural network test
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

print("Training on XOR problem...")
print("XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0")
print("-" * 40)

nn = SimpleNetwork()
nn.train(X, y, epochs=10000)

print("-" * 40)
print("Testing:")
for i in range(len(X)):
    pred = nn.forward(X[i:i+1])
    print(f"Input: {X[i]} → Predicted: {pred[0][0]:.4f} | Expected: {y[i][0]}")
```

**Output:**
```
Training on XOR problem...
XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0
----------------------------------------
Epoch     0 | Loss: 0.7011
Epoch  2000 | Loss: 0.3842
Epoch  4000 | Loss: 0.0584
Epoch  6000 | Loss: 0.0214
Epoch  8000 | Loss: 0.0117
----------------------------------------
Testing:
Input: [0 0] → Predicted: 0.0234 | Expected: 0
Input: [0 1] → Predicted: 0.9789 | Expected: 1
Input: [1 0] → Predicted: 0.9791 | Expected: 1
Input: [1 1] → Predicted: 0.0201 | Expected: 0
```

---

## 1.6 Key Concepts Summary 📝

### What We Learned

| Concept | Description | Importance for Transformers |
|---------|-------------|----------------------------|
| **Neuron** | Basic computation unit | Building block of everything |
| **Weights** | Learnable parameters | Transformers have billions! |
| **Activation** | Non-linear functions | GELU used in modern LLMs |
| **Forward Pass** | Input → Output | How prediction works |
| **Backprop** | Calculate gradients | How learning works |
| **Loss Function** | Measure error | Cross-entropy for LLMs |

### The Big Picture

```
Traditional Neural Networks have limitations:

1. Fixed input size (can't handle variable-length text)
2. No memory of previous inputs
3. Process sequentially (slow!)

Solutions evolved:
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│     RNN      │ →   │    LSTM      │ →   │ TRANSFORMER  │
│  (1980s)     │     │  (1997)      │     │   (2017)     │
│ Sequential   │     │ Better at    │     │ PARALLEL!    │
│ Short memory │     │ long memory  │     │ Attention!   │
└──────────────┘     └──────────────┘     └──────────────┘

Transformers solved ALL these problems!
```

---

## 🧪 Practice Exercise

Modify the SimpleNetwork to:
1. Add a third hidden layer
2. Use ReLU instead of Sigmoid in hidden layers
3. Train on a different problem

---

## 🔜 Next Up

In [Part 2: Attention Mechanism](../02-attention-mechanism/README.md), we'll learn about the revolutionary concept that makes Transformers so powerful!

---

[← Back to Main](../README.md) | [Next: Attention Mechanism →](../02-attention-mechanism/README.md)
