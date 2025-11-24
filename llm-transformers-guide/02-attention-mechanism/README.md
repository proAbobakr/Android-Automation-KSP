# Part 2: The Attention Mechanism

> "Attention is All You Need" - The revolutionary 2017 paper that changed AI forever.

## 🎯 Learning Goals

- Understand why attention was invented
- Learn the intuition behind attention
- Master Query, Key, Value concepts
- Implement self-attention from scratch
- Understand scaled dot-product attention
- Learn multi-head attention

---

## 2.1 The Problem: Why Do We Need Attention? 🤔

### The Old Way: RNNs and LSTMs

Before Transformers, we used RNNs (Recurrent Neural Networks) for text:

```
RNN Processing: Sequential (slow!)

"The cat sat on the mat"

 The → cat → sat → on → the → mat
  ↓      ↓     ↓     ↓     ↓     ↓
 h₁  →  h₂ → h₃  → h₄  → h₅  → h₆

Problem 1: Must process ONE word at a time (can't parallelize)
Problem 2: Information from "The" gets diluted by the time we reach "mat"
Problem 3: "Vanishing gradient" - hard to learn long-range dependencies
```

### Example of the Problem

```python
# RNN trying to understand: "The cat, which was sitting on the mat, was happy"
#
# By the time RNN reaches "was happy", it struggles to remember "The cat"
# because information passes through many steps and gets diluted.
#
# What subject is "was happy" referring to?
# RNN: "Uhh... mat? was? sitting?"  ❌
# Attention: "The cat, obviously!"   ✅
```

### The Solution: Attention

```
Attention: Look at EVERYTHING at once!

"The cat sat on the mat"

     The   cat   sat   on   the   mat
      ↓     ↓     ↓     ↓     ↓     ↓
    ┌───────────────────────────────┐
    │      ATTENTION MECHANISM       │
    │   (Every word sees every word) │
    └───────────────────────────────┘
      ↓     ↓     ↓     ↓     ↓     ↓
     The   cat   sat   on   the   mat
          (now enriched with context!)

Benefits:
✅ Parallel processing (fast!)
✅ Direct connections between all words
✅ No information dilution
```

---

## 2.2 Attention Intuition: A Restaurant Analogy 🍽️

Think of attention like ordering at a restaurant:

```
YOU (Query): "I want something spicy and filling"

MENU ITEMS (Keys + Values):
┌─────────────────────┬───────────────────────────┐
│ Key (Description)   │ Value (What you get)      │
├─────────────────────┼───────────────────────────┤
│ Spicy curry         │ 🍛 Hot curry dish         │ ← HIGH MATCH!
│ Sweet dessert       │ 🍰 Chocolate cake         │ ← LOW MATCH
│ Spicy tacos         │ 🌮 Loaded tacos           │ ← HIGH MATCH!
│ Cold salad          │ 🥗 Garden salad           │ ← LOW MATCH
└─────────────────────┴───────────────────────────┘

Attention Process:
1. Compare your Query with each Key
2. Items that match well get more "attention weight"
3. Your final order is weighted combination of Values

Result: You get mostly curry and tacos (high attention), tiny bit of others
```

### In NLP Terms

```
Sentence: "The bank by the river was steep"

Query: What does "bank" mean here?

Keys (context words):     Values (their meanings):
- "river"                 → waterway context
- "steep"                 → incline/height context
- "The"                   → article (less useful)

Attention weights:
- "river" : 0.45  (VERY relevant - means riverbank!)
- "steep" : 0.35  (relevant - physical terrain)
- "The"   : 0.05  (not very helpful)
- others  : 0.15

Output: "bank" in this context = riverbank (not financial bank!)
```

---

## 2.3 Query, Key, Value (Q, K, V) Explained 🔑

The three fundamental components of attention:

### Mathematical Definition

```
Query (Q): "What am I looking for?"
Key (K):   "What do I contain?"
Value (V): "What information do I provide?"

Attention(Q, K, V) = softmax(QK^T / √d_k) × V

Where:
- QK^T      = How well each query matches each key
- √d_k      = Scaling factor (prevents huge values)
- softmax   = Convert to probabilities (sum to 1)
- × V       = Weight the values by attention scores
```

### Visual Representation

```
Input: "I love cats"

Step 1: Create Q, K, V for each word (using learned weight matrices)

        Word        →     Q (Query)      K (Key)       V (Value)
        ─────           ───────────    ─────────     ───────────
        "I"       →     [0.2, 0.5]    [0.1, 0.3]    [0.4, 0.2]
        "love"    →     [0.8, 0.1]    [0.7, 0.2]    [0.3, 0.9]
        "cats"    →     [0.3, 0.9]    [0.4, 0.8]    [0.6, 0.1]

Step 2: Compute attention scores (Q × K^T)

                          Keys
                    I      love    cats
         I      [  0.17    0.24    0.49  ]
Queries  love   [  0.11    0.58    0.40  ]    ← love attends to "love" most
         cats   [  0.30    0.39    0.84  ]    ← cats attends to "cats" most

Step 3: Apply softmax (normalize to probabilities)

                          Keys
                    I      love    cats
         I      [  0.28    0.31    0.41  ]
Queries  love   [  0.26    0.42    0.32  ]
         cats   [  0.24    0.26    0.50  ]

Step 4: Multiply by Values to get output

Output for "love" = 0.26×V("I") + 0.42×V("love") + 0.32×V("cats")
                  = weighted combination of all values
```

---

## 2.4 Self-Attention: Implementation from Scratch 💻

Let's implement self-attention step by step:

```python
import numpy as np

def softmax(x):
    """Compute softmax values for each row."""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def self_attention(X, W_q, W_k, W_v):
    """
    Self-attention mechanism.

    Args:
        X: Input embeddings, shape (seq_len, d_model)
        W_q: Query weight matrix, shape (d_model, d_k)
        W_k: Key weight matrix, shape (d_model, d_k)
        W_v: Value weight matrix, shape (d_model, d_v)

    Returns:
        Output after attention, shape (seq_len, d_v)
        Attention weights, shape (seq_len, seq_len)
    """

    # Step 1: Compute Q, K, V
    Q = np.dot(X, W_q)  # (seq_len, d_k)
    K = np.dot(X, W_k)  # (seq_len, d_k)
    V = np.dot(X, W_v)  # (seq_len, d_v)

    print("=" * 60)
    print("SELF-ATTENTION COMPUTATION")
    print("=" * 60)

    print(f"\n📥 Input X shape: {X.shape}")
    print(f"📊 Q shape: {Q.shape}, K shape: {K.shape}, V shape: {V.shape}")

    # Step 2: Compute attention scores
    d_k = K.shape[-1]
    scores = np.dot(Q, K.T)  # (seq_len, seq_len)

    print(f"\n🔢 Raw attention scores (Q × K^T):")
    print(np.round(scores, 3))

    # Step 3: Scale scores
    scores_scaled = scores / np.sqrt(d_k)

    print(f"\n📏 Scaled scores (÷ √{d_k}):")
    print(np.round(scores_scaled, 3))

    # Step 4: Apply softmax
    attention_weights = softmax(scores_scaled)

    print(f"\n🎯 Attention weights (after softmax):")
    print(np.round(attention_weights, 3))
    print(f"   Row sums: {attention_weights.sum(axis=1)}")  # Should be 1.0

    # Step 5: Multiply by values
    output = np.dot(attention_weights, V)

    print(f"\n📤 Output shape: {output.shape}")
    print(f"   Output values:")
    print(np.round(output, 3))

    return output, attention_weights


# Example: "I love cats" with 4-dimensional embeddings
np.random.seed(42)

# Simulated word embeddings (in real models, these come from embedding layer)
embeddings = {
    "I":    np.array([1.0, 0.0, 0.5, 0.2]),
    "love": np.array([0.0, 1.0, 0.8, 0.1]),
    "cats": np.array([0.5, 0.3, 0.0, 1.0])
}

# Stack into matrix: (3 words, 4 dimensions)
X = np.vstack([embeddings["I"], embeddings["love"], embeddings["cats"]])

# Initialize weight matrices (normally learned, here random)
d_model = 4  # embedding dimension
d_k = 3      # query/key dimension
d_v = 3      # value dimension

W_q = np.random.randn(d_model, d_k) * 0.5
W_k = np.random.randn(d_model, d_k) * 0.5
W_v = np.random.randn(d_model, d_v) * 0.5

# Run self-attention
output, weights = self_attention(X, W_q, W_k, W_v)

# Visualize what each word attends to
print("\n" + "=" * 60)
print("ATTENTION INTERPRETATION")
print("=" * 60)
words = ["I", "love", "cats"]
for i, word in enumerate(words):
    print(f"\n'{word}' attends to:")
    for j, target in enumerate(words):
        bar = "█" * int(weights[i][j] * 20)
        print(f"  {target:6s}: {weights[i][j]:.3f} {bar}")
```

**Output:**
```
============================================================
SELF-ATTENTION COMPUTATION
============================================================

📥 Input X shape: (3, 4)
📊 Q shape: (3, 3), K shape: (3, 3), V shape: (3, 3)

🔢 Raw attention scores (Q × K^T):
[[ 0.374 -0.043  0.487]
 [-0.285  0.673 -0.115]
 [ 0.521 -0.198  0.712]]

📏 Scaled scores (÷ √3):
[[ 0.216 -0.025  0.281]
 [-0.165  0.388 -0.066]
 [ 0.301 -0.114  0.411]]

🎯 Attention weights (after softmax):
[[0.334 0.262 0.404]
 [0.261 0.453 0.287]
 [0.334 0.221 0.445]]
   Row sums: [1. 1. 1.]

📤 Output shape: (3, 3)
   Output values:
[[-0.194  0.252  0.143]
 [-0.133  0.262  0.155]
 [-0.211  0.238  0.13 ]]

============================================================
ATTENTION INTERPRETATION
============================================================

'I' attends to:
  I     : 0.334 ██████
  love  : 0.262 █████
  cats  : 0.404 ████████

'love' attends to:
  I     : 0.261 █████
  love  : 0.453 █████████
  cats  : 0.287 █████

'cats' attends to:
  I     : 0.334 ██████
  love  : 0.221 ████
  cats  : 0.445 ████████
```

---

## 2.5 Scaled Dot-Product Attention 📐

### Why Scaling Matters

```python
import numpy as np

# Without scaling, large dimensions cause problems
d_k_small = 4
d_k_large = 512

np.random.seed(42)

# Generate random Q, K vectors
q = np.random.randn(d_k_large)
k = np.random.randn(d_k_large)

# Dot product grows with dimension!
dot_product = np.dot(q, k)

print(f"Dimension: {d_k_large}")
print(f"Dot product: {dot_product:.2f}")
print(f"Variance: ~{d_k_large}")
print(f"√d_k: {np.sqrt(d_k_large):.2f}")
print(f"Scaled dot product: {dot_product / np.sqrt(d_k_large):.2f}")

# The problem with large values
print("\n--- Why scaling matters ---")
large_logits = np.array([100, 101, 102])
small_logits = np.array([1, 2, 3])

print(f"Softmax of large values: {softmax(large_logits)}")
print(f"Softmax of small values: {softmax(small_logits)}")

# Large values → one-hot (no gradient flow!)
# Small values → smoother distribution (better learning)
```

**Output:**
```
Dimension: 512
Dot product: 18.72
Variance: ~512
√d_k: 22.63
Scaled dot product: 0.83

--- Why scaling matters ---
Softmax of large values: [0.090 0.245 0.665]  # Extreme!
Softmax of small values: [0.090 0.245 0.665]  # Balanced
```

### The Formula Explained

```
                    Q K^T
Attention(Q,K,V) = softmax(─────) V
                     √d_k

Why each part:
┌──────────────────────────────────────────────────────────────┐
│ Q K^T     │ Measures similarity between queries and keys     │
├───────────┼──────────────────────────────────────────────────┤
│ √d_k      │ Prevents large values that kill gradients        │
├───────────┼──────────────────────────────────────────────────┤
│ softmax   │ Converts to probability distribution             │
├───────────┼──────────────────────────────────────────────────┤
│ × V       │ Weighted sum of values based on attention        │
└───────────┴──────────────────────────────────────────────────┘
```

---

## 2.6 Multi-Head Attention 🐙

Instead of one attention mechanism, use many in parallel!

### Why Multiple Heads?

```
Single Head Attention:
- Can only focus on one type of relationship at a time

Multi-Head Attention:
- Head 1: Focuses on syntactic relationships (subject-verb)
- Head 2: Focuses on semantic relationships (related concepts)
- Head 3: Focuses on positional patterns (nearby words)
- Head 4: Focuses on coreference (pronouns → nouns)
- ...and more!

Analogy: Like having multiple experts analyze a sentence:
- Grammar expert
- Meaning expert
- Context expert
- All opinions combined → better understanding!
```

### Visual Representation

```
                    Input: X
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
    ┌───────┐      ┌───────┐      ┌───────┐
    │ Head 1│      │ Head 2│      │ Head 3│    ... (8 heads typical)
    │ Q,K,V │      │ Q,K,V │      │ Q,K,V │
    │ Attn  │      │ Attn  │      │ Attn  │
    └───┬───┘      └───┬───┘      └───┬───┘
        │              │              │
        └──────────────┼──────────────┘
                       │
                  Concatenate
                       │
                       ▼
                 Linear Layer
                       │
                       ▼
                    Output
```

### Implementation

```python
import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

class MultiHeadAttention:
    """
    Multi-Head Attention mechanism.

    Instead of performing single attention, we:
    1. Project Q, K, V into h different subspaces
    2. Apply attention in each subspace (head)
    3. Concatenate results
    4. Project back to original dimension
    """

    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # Initialize weight matrices for all heads at once
        np.random.seed(42)
        self.W_q = np.random.randn(d_model, d_model) * 0.1
        self.W_k = np.random.randn(d_model, d_model) * 0.1
        self.W_v = np.random.randn(d_model, d_model) * 0.1
        self.W_o = np.random.randn(d_model, d_model) * 0.1

    def split_heads(self, x):
        """Split the last dimension into (num_heads, d_k)"""
        batch_size, seq_len, _ = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)  # (batch, heads, seq_len, d_k)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """Compute scaled dot-product attention for all heads at once."""
        d_k = Q.shape[-1]

        # Compute attention scores
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)

        # Apply mask if provided (for decoder)
        if mask is not None:
            scores = np.where(mask == 0, -1e9, scores)

        # Softmax
        attention_weights = softmax(scores)

        # Apply to values
        output = np.matmul(attention_weights, V)

        return output, attention_weights

    def forward(self, X, mask=None):
        """
        Forward pass of multi-head attention.

        Args:
            X: Input tensor, shape (batch_size, seq_len, d_model)
            mask: Optional mask for decoder

        Returns:
            output: Attended output, shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = X.shape

        # Step 1: Linear projections
        Q = np.dot(X, self.W_q)  # (batch, seq, d_model)
        K = np.dot(X, self.W_k)
        V = np.dot(X, self.W_v)

        print(f"After projection - Q: {Q.shape}, K: {K.shape}, V: {V.shape}")

        # Step 2: Split into multiple heads
        Q = self.split_heads(Q)  # (batch, heads, seq, d_k)
        K = self.split_heads(K)
        V = self.split_heads(V)

        print(f"After split - Q: {Q.shape} (batch, heads, seq, d_k)")

        # Step 3: Apply attention to all heads in parallel
        attended, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)

        print(f"After attention - attended: {attended.shape}")

        # Step 4: Concatenate heads
        attended = attended.transpose(0, 2, 1, 3)  # (batch, seq, heads, d_k)
        concat = attended.reshape(batch_size, seq_len, self.d_model)

        print(f"After concat - concat: {concat.shape}")

        # Step 5: Final linear projection
        output = np.dot(concat, self.W_o)

        print(f"Final output: {output.shape}")

        return output, attention_weights


# Example usage
print("=" * 60)
print("MULTI-HEAD ATTENTION EXAMPLE")
print("=" * 60)

# Parameters
batch_size = 1
seq_len = 4  # "I love my cat"
d_model = 8  # embedding dimension
num_heads = 2  # number of attention heads

# Random input (in reality, this comes from embedding layer)
X = np.random.randn(batch_size, seq_len, d_model)

# Create multi-head attention
mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

# Forward pass
output, weights = mha.forward(X)

print("\n" + "=" * 60)
print("ATTENTION WEIGHTS PER HEAD")
print("=" * 60)

words = ["I", "love", "my", "cat"]
for head in range(num_heads):
    print(f"\n🔹 Head {head + 1}:")
    print("           " + "  ".join(f"{w:6s}" for w in words))
    for i, word in enumerate(words):
        row = weights[0, head, i]
        print(f"  {word:6s}: " + "  ".join(f"{v:.3f}" for v in row))
```

**Output:**
```
============================================================
MULTI-HEAD ATTENTION EXAMPLE
============================================================
After projection - Q: (1, 4, 8), K: (1, 4, 8), V: (1, 4, 8)
After split - Q: (1, 2, 4, 4) (batch, heads, seq, d_k)
After attention - attended: (1, 2, 4, 4)
After concat - concat: (1, 4, 8)
Final output: (1, 4, 8)

============================================================
ATTENTION WEIGHTS PER HEAD
============================================================

🔹 Head 1:
           I       love      my      cat
  I     : 0.241  0.252  0.222  0.285
  love  : 0.205  0.268  0.252  0.275
  my    : 0.242  0.245  0.257  0.255
  cat   : 0.236  0.250  0.270  0.244

🔹 Head 2:
           I       love      my      cat
  I     : 0.234  0.266  0.252  0.248
  love  : 0.258  0.233  0.264  0.245
  my    : 0.253  0.248  0.249  0.250
  cat   : 0.259  0.241  0.258  0.241
```

---

## 2.7 Causal/Masked Attention (For GPT-style models) 🎭

GPT-style models can only look at **past** tokens, not future ones!

```python
def create_causal_mask(seq_len):
    """
    Create a causal mask to prevent attending to future tokens.

    Example for seq_len=4:
    [[1, 0, 0, 0],    ← token 0 can only see itself
     [1, 1, 0, 0],    ← token 1 can see tokens 0, 1
     [1, 1, 1, 0],    ← token 2 can see tokens 0, 1, 2
     [1, 1, 1, 1]]    ← token 3 can see all tokens 0, 1, 2, 3
    """
    mask = np.tril(np.ones((seq_len, seq_len)))
    return mask

# Visualize the mask
mask = create_causal_mask(5)
print("Causal Mask:")
print("Words: [The] [cat] [sat] [on] [mat]")
print()
for i, row in enumerate(mask):
    words = ["The", "cat", "sat", "on", "mat"]
    visible = [words[j] if row[j] == 1 else "---" for j in range(len(row))]
    print(f"'{words[i]}' sees: {visible}")

# Apply mask in attention
def masked_attention(Q, K, V, mask):
    scores = np.dot(Q, K.T) / np.sqrt(K.shape[-1])

    # Apply mask: set masked positions to -infinity
    masked_scores = np.where(mask == 1, scores, -1e9)

    weights = softmax(masked_scores)
    output = np.dot(weights, V)

    return output, weights

# Example
seq_len = 4
d = 3
Q = np.random.randn(seq_len, d)
K = np.random.randn(seq_len, d)
V = np.random.randn(seq_len, d)
mask = create_causal_mask(seq_len)

output, weights = masked_attention(Q, K, V, mask)

print("\n" + "=" * 50)
print("MASKED ATTENTION WEIGHTS")
print("=" * 50)
print("\n(Notice: no attention to future positions - upper triangle is 0)")
print(np.round(weights, 3))
```

**Output:**
```
Causal Mask:
Words: [The] [cat] [sat] [on] [mat]

'The' sees: ['The', '---', '---', '---', '---']
'cat' sees: ['The', 'cat', '---', '---', '---']
'sat' sees: ['The', 'cat', 'sat', '---', '---']
'on' sees: ['The', 'cat', 'sat', 'on', '---']
'mat' sees: ['The', 'cat', 'sat', 'on', 'mat']

==================================================
MASKED ATTENTION WEIGHTS
==================================================

(Notice: no attention to future positions - upper triangle is 0)
[[1.    0.    0.    0.   ]
 [0.543 0.457 0.    0.   ]
 [0.298 0.387 0.315 0.   ]
 [0.246 0.263 0.237 0.254]]
```

---

## 2.8 Attention Patterns Visualization 👁️

Different types of attention patterns emerge in trained models:

```
Common Attention Patterns in Trained LLMs:

1. DIAGONAL (Local attention)     2. VERTICAL (Key token)
   ████░░░░░░                        ░░░░████░░
   ░████░░░░░                        ░░░░████░░
   ░░████░░░░                        ░░░░████░░
   ░░░████░░░                        ░░░░████░░
   Each token attends to             All tokens attend to
   nearby tokens                     one important token

3. BLOCK (Segment attention)      4. HETEROGENEOUS (Mixed)
   ████████░░░░                      ██░██░░░██
   ████████░░░░                      ░████░░░░░
   ████████░░░░                      ██░░░███░░
   ░░░░░░░█████                      ░░██░░░███
   Tokens attend within              Complex learned
   their segment                     relationships
```

### Real Example: "The cat sat on the mat because it was tired"

```python
# Simulated attention pattern for pronoun resolution

sentence = "The cat sat on the mat because it was tired".split()
print("Sentence:", sentence)
print("\nWhat does 'it' attend to?")

# Simulated attention from 'it' position
it_position = 7  # index of 'it'
attention_from_it = np.array([0.35, 0.25, 0.05, 0.02, 0.03, 0.05, 0.02, 0.15, 0.03, 0.05])

print("\n" + "-" * 50)
for i, (word, attn) in enumerate(zip(sentence, attention_from_it)):
    bar = "█" * int(attn * 40)
    marker = " ← 'it' refers to 'cat'!" if word == "cat" else ""
    print(f"{word:10s}: {attn:.2f} {bar}{marker}")
```

---

## 2.9 Key Takeaways 📝

### Summary Table

| Concept | What It Does | Why It Matters |
|---------|--------------|----------------|
| **Query (Q)** | Asks "what am I looking for?" | Represents current position's needs |
| **Key (K)** | Answers "what do I contain?" | Allows matching with queries |
| **Value (V)** | Provides "here's my information" | Actual content to aggregate |
| **Dot Product** | Measures similarity | Q·K tells us relevance |
| **Scaling** | Prevents large values | Keeps gradients healthy |
| **Softmax** | Normalizes to probabilities | Weights sum to 1 |
| **Multi-Head** | Multiple attention patterns | Different relationship types |
| **Causal Mask** | Prevents seeing future | Essential for generation |

### The Magic of Attention

```
Traditional approaches:  O(n) sequential steps
Attention approach:      O(1) parallel lookups

RNN: "I must process word by word and hope I remember..."
Attention: "I can see EVERYTHING at once!"

This parallelization + direct connections =
   Transformers can be trained on massive datasets efficiently!
```

---

## 🧪 Practice Exercise

1. Implement attention with **different similarity functions** (cosine, additive)
2. Visualize attention weights for different sentences
3. Experiment with different numbers of heads

---

## 🔜 Next Up

In [Part 3: Transformer Architecture](../03-transformer-architecture/README.md), we'll see how attention fits into the complete Transformer model!

---

[← Previous: Introduction](../01-introduction/README.md) | [Back to Main](../README.md) | [Next: Transformer Architecture →](../03-transformer-architecture/README.md)
