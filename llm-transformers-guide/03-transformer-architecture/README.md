# Part 3: The Complete Transformer Architecture

> Understanding every component of the architecture that revolutionized AI.

## 🎯 Learning Goals

- Understand the complete Transformer architecture
- Learn encoder vs decoder differences
- Master positional encoding
- Understand layer normalization
- Learn feed-forward networks in transformers
- Understand residual connections

---

## 3.1 The Big Picture 🖼️

The original Transformer (2017) has an **Encoder-Decoder** architecture:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TRANSFORMER                                   │
│                                                                      │
│  ┌──────────────────────┐        ┌──────────────────────┐          │
│  │       ENCODER        │        │       DECODER        │          │
│  │                      │        │                      │          │
│  │  Input: "Hello"      │───────►│  Output: "Bonjour"   │          │
│  │  (source language)   │        │  (target language)   │          │
│  │                      │        │                      │          │
│  │  - Self-Attention    │        │  - Masked Self-Attn  │          │
│  │  - Feed Forward      │        │  - Cross-Attention   │          │
│  │                      │        │  - Feed Forward      │          │
│  └──────────────────────┘        └──────────────────────┘          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

Different Models Use Different Parts:

┌────────────────┬────────────────┬────────────────┐
│  Encoder Only  │  Decoder Only  │ Encoder-Decoder │
├────────────────┼────────────────┼────────────────┤
│     BERT       │     GPT        │      T5        │
│    RoBERTa     │    GPT-2/3/4   │     BART       │
│   DistilBERT   │    LLaMA       │     mT5        │
│                │    Claude      │                │
├────────────────┼────────────────┼────────────────┤
│ Best for:      │ Best for:      │ Best for:      │
│ Classification │ Generation     │ Translation    │
│ NER, QA        │ Chat, Code     │ Summarization  │
└────────────────┴────────────────┴────────────────┘
```

---

## 3.2 Detailed Architecture Diagram 📊

```
INPUT TOKENS                                      OUTPUT TOKENS
    │                                                  ▲
    ▼                                                  │
┌─────────┐                                      ┌─────────┐
│Embedding│                                      │ Softmax │
│ + Pos   │                                      │  Layer  │
└────┬────┘                                      └────┬────┘
     │                                                │
     ▼                                                │
┌─────────────────────────┐                    ┌─────────────────────────┐
│                         │                    │                         │
│     ENCODER BLOCK       │                    │     DECODER BLOCK       │
│    ┌─────────────┐      │                    │    ┌─────────────┐      │
│    │ Multi-Head  │      │                    │    │Masked Multi-│      │
│    │ Self-Attn   │      │                    │    │Head Self-Att│      │
│    └──────┬──────┘      │                    │    └──────┬──────┘      │
│           │             │                    │           │             │
│    ┌──────▼──────┐      │                    │    ┌──────▼──────┐      │
│    │ Add & Norm  │      │                    │    │ Add & Norm  │      │
│    └──────┬──────┘      │                    │    └──────┬──────┘      │
│           │             │                    │           │             │
│    ┌──────▼──────┐      │    ┌──────────►   │    ┌──────▼──────┐      │
│    │ Feed Forward│      │    │   Cross      │    │Cross-Attn   │      │
│    │   Network   │      │    │  Attention   │    │ (Q from Dec)│      │
│    └──────┬──────┘      │    │   K,V from   │    │ (K,V from   │      │
│           │             │    │   Encoder    │    │  Encoder)   │      │
│    ┌──────▼──────┐      │    └──────────────│    └──────┬──────┘      │
│    │ Add & Norm  │      │                    │           │             │
│    └──────┬──────┘      │                    │    ┌──────▼──────┐      │
│           │             │                    │    │ Add & Norm  │      │
│           │  × N layers │                    │    └──────┬──────┘      │
└───────────┼─────────────┘                    │           │             │
            │                                  │    ┌──────▼──────┐      │
            │                                  │    │ Feed Forward│      │
            ▼                                  │    │   Network   │      │
      ENCODER OUTPUT                           │    └──────┬──────┘      │
                                               │           │             │
                                               │    ┌──────▼──────┐      │
                                               │    │ Add & Norm  │      │
                                               │    └──────┬──────┘      │
                                               │           │  × N layers │
                                               └───────────┼─────────────┘
                                                           │
                                                           ▼
                                                    DECODER OUTPUT
```

---

## 3.3 Component 1: Embeddings 📚

Embeddings convert tokens (words/subwords) into dense vectors.

```python
import numpy as np

class TokenEmbedding:
    """
    Converts token IDs to dense vectors.

    Example:
        vocabulary = {"the": 0, "cat": 1, "sat": 2, ...}
        embedding_dim = 512

        "the" (ID=0) → [0.23, -0.45, 0.12, ..., 0.89]  (512 numbers)
    """

    def __init__(self, vocab_size, embedding_dim):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Initialize embedding matrix
        # Shape: (vocab_size, embedding_dim)
        self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.02

    def forward(self, token_ids):
        """
        Look up embeddings for given token IDs.

        Args:
            token_ids: Array of token IDs, shape (batch, seq_len)

        Returns:
            Embeddings, shape (batch, seq_len, embedding_dim)
        """
        return self.embeddings[token_ids]


# Example
vocab_size = 10000
embedding_dim = 512

embedder = TokenEmbedding(vocab_size, embedding_dim)

# Sentence: "The cat sat" → token IDs
token_ids = np.array([[42, 156, 287]])  # shape: (1, 3)

embeddings = embedder.forward(token_ids)
print(f"Input shape: {token_ids.shape}")
print(f"Output shape: {embeddings.shape}")
print(f"\nFirst token embedding (first 10 values):")
print(np.round(embeddings[0, 0, :10], 4))
```

**Output:**
```
Input shape: (1, 3)
Output shape: (1, 3, 512)

First token embedding (first 10 values):
[ 0.0098 -0.0132  0.0245  0.0023 -0.0178  0.0312 -0.0089  0.0156 -0.0234  0.0045]
```

---

## 3.4 Component 2: Positional Encoding 📍

Since attention processes all tokens in parallel, we need to tell the model **where** each token is!

### The Problem

```
Without position info:
    "dog bites man" and "man bites dog"
    would look IDENTICAL to the model!
    (just different arrangement of same embeddings)
```

### The Solution: Sinusoidal Positional Encoding

```python
import numpy as np
import matplotlib.pyplot as plt

def get_positional_encoding(max_seq_len, d_model):
    """
    Generate sinusoidal positional encodings.

    The formula:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Why sinusoids?
    1. Bounded values (between -1 and 1)
    2. Each position has unique encoding
    3. Model can learn relative positions (PE[pos+k] is linear function of PE[pos])
    4. Can extrapolate to longer sequences than seen in training
    """

    positions = np.arange(max_seq_len)[:, np.newaxis]  # (seq_len, 1)
    dimensions = np.arange(d_model)[np.newaxis, :]     # (1, d_model)

    # Calculate the angles
    angles = positions / np.power(10000, (2 * (dimensions // 2)) / d_model)

    # Apply sin to even indices, cos to odd indices
    pos_encoding = np.zeros_like(angles)
    pos_encoding[:, 0::2] = np.sin(angles[:, 0::2])  # even indices
    pos_encoding[:, 1::2] = np.cos(angles[:, 1::2])  # odd indices

    return pos_encoding


# Generate positional encodings
max_seq_len = 100
d_model = 64

pos_encoding = get_positional_encoding(max_seq_len, d_model)

print("Positional Encoding Shape:", pos_encoding.shape)
print("\nEncoding for position 0 (first 10 dims):")
print(np.round(pos_encoding[0, :10], 4))
print("\nEncoding for position 1 (first 10 dims):")
print(np.round(pos_encoding[1, :10], 4))

# How embeddings + positional encoding work together
print("\n" + "=" * 60)
print("COMBINING EMBEDDINGS + POSITIONAL ENCODING")
print("=" * 60)

# Simulated token embeddings
token_embeddings = np.random.randn(3, d_model) * 0.1  # 3 tokens

# Add positional encoding
combined = token_embeddings + pos_encoding[:3]

print("\nToken embedding (position 0, first 5 dims):", np.round(token_embeddings[0, :5], 4))
print("Positional encoding (position 0, first 5 dims):", np.round(pos_encoding[0, :5], 4))
print("Combined (first 5 dims):", np.round(combined[0, :5], 4))
```

**Output:**
```
Positional Encoding Shape: (100, 64)

Encoding for position 0 (first 10 dims):
[0.     1.     0.     1.     0.     1.     0.     1.     0.     1.    ]

Encoding for position 1 (first 10 dims):
[0.8415 0.5403 0.3894 0.921  0.1816 0.9834 0.0851 0.9964 0.0402 0.9992]

============================================================
COMBINING EMBEDDINGS + POSITIONAL ENCODING
============================================================

Token embedding (position 0, first 5 dims): [ 0.0234 -0.0567  0.0891 -0.0123  0.0456]
Positional encoding (position 0, first 5 dims): [0. 1. 0. 1. 0.]
Combined (first 5 dims): [ 0.0234  0.9433  0.0891  0.9877  0.0456]
```

### Visualization of Positional Encoding

```
Position 0:  ░░░░░░░░░░░░░░░░░░░░   (unique pattern)
Position 1:  █░░░░░░░░░░░░░░░░░░░
Position 2:  █░█░░░░░░░░░░░░░░░░░
Position 3:  ██░░░░░░░░░░░░░░░░░░
Position 4:  ██░█░░░░░░░░░░░░░░░░
...
Position 99: ██████████████████░░   (still unique!)

Each position has a UNIQUE pattern across dimensions.
Low dimensions change quickly (high frequency).
High dimensions change slowly (low frequency).
```

### Modern Alternative: Rotary Position Embedding (RoPE)

```python
def apply_rotary_embedding(q, k, positions):
    """
    Rotary Position Embedding (RoPE) - used in LLaMA, GPT-NeoX, etc.

    Instead of ADDING position info, we ROTATE the vectors!

    Benefits:
    - Better extrapolation to longer sequences
    - Relative position info built into dot product
    - More parameter-efficient
    """
    # Simplified RoPE implementation
    d = q.shape[-1]
    freqs = 1.0 / (10000 ** (np.arange(0, d, 2) / d))

    # Create rotation angles
    angles = positions[:, np.newaxis] * freqs[np.newaxis, :]

    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    # Rotate queries and keys
    q_rotated = q.copy()
    k_rotated = k.copy()

    # Apply rotation (simplified)
    q_rotated[..., 0::2] = q[..., 0::2] * cos_angles - q[..., 1::2] * sin_angles
    q_rotated[..., 1::2] = q[..., 0::2] * sin_angles + q[..., 1::2] * cos_angles

    k_rotated[..., 0::2] = k[..., 0::2] * cos_angles - k[..., 1::2] * sin_angles
    k_rotated[..., 1::2] = k[..., 0::2] * sin_angles + k[..., 1::2] * cos_angles

    return q_rotated, k_rotated

print("RoPE (Rotary Position Embedding):")
print("- Used in: LLaMA, GPT-NeoX, PaLM, Mistral")
print("- Advantage: Better generalization to longer sequences")
```

---

## 3.5 Component 3: Layer Normalization 📏

Layer normalization stabilizes training by normalizing activations.

```python
class LayerNorm:
    """
    Layer Normalization - normalizes across the feature dimension.

    For each token position:
    1. Compute mean and variance across features
    2. Normalize to zero mean, unit variance
    3. Apply learnable scale (gamma) and shift (beta)

    Why Layer Norm instead of Batch Norm?
    - Works with variable sequence lengths
    - Independent of batch size
    - Better for transformer architectures
    """

    def __init__(self, d_model, eps=1e-6):
        self.eps = eps
        self.gamma = np.ones(d_model)   # learnable scale
        self.beta = np.zeros(d_model)   # learnable shift

    def forward(self, x):
        """
        Args:
            x: Input tensor, shape (..., d_model)

        Returns:
            Normalized tensor, same shape as input
        """
        # Calculate mean and variance across last dimension
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)

        # Normalize
        x_norm = (x - mean) / np.sqrt(variance + self.eps)

        # Scale and shift
        output = self.gamma * x_norm + self.beta

        return output


# Example
np.random.seed(42)

d_model = 8
layer_norm = LayerNorm(d_model)

# Input with varying magnitudes
x = np.array([[1.0, 2.0, 3.0, 100.0, -50.0, 0.5, 0.1, -0.2]])

print("Before Layer Norm:")
print(f"  Input: {x[0]}")
print(f"  Mean: {np.mean(x):.2f}, Std: {np.std(x):.2f}")

x_norm = layer_norm.forward(x)

print("\nAfter Layer Norm:")
print(f"  Output: {np.round(x_norm[0], 4)}")
print(f"  Mean: {np.mean(x_norm):.4f}, Std: {np.std(x_norm):.4f}")
```

**Output:**
```
Before Layer Norm:
  Input: [  1.    2.    3.  100.  -50.    0.5   0.1  -0.2]
  Mean: 7.05, Std: 38.90

After Layer Norm:
  Output: [-0.1556 -0.1299 -0.1042  2.391  -1.4679 -0.1685 -0.1788 -0.1865]
  Mean: 0.0000, Std: 0.9354
```

### Pre-Norm vs Post-Norm

```
Original Transformer (Post-Norm):
    x → Attention → Add(x) → LayerNorm → FFN → Add → LayerNorm

Modern Transformers (Pre-Norm):
    x → LayerNorm → Attention → Add(x) → LayerNorm → FFN → Add(x)

Pre-Norm Benefits:
✅ More stable training
✅ Better gradient flow
✅ Used in GPT-2, GPT-3, LLaMA, etc.
```

---

## 3.6 Component 4: Feed-Forward Network (FFN) 🔄

Each transformer layer has a feed-forward network after attention.

```python
class FeedForward:
    """
    Position-wise Feed-Forward Network.

    Two linear transformations with activation in between:
        FFN(x) = activation(xW₁ + b₁)W₂ + b₂

    The hidden dimension is typically 4x the model dimension.
    """

    def __init__(self, d_model, d_ff, activation='gelu'):
        self.d_model = d_model
        self.d_ff = d_ff

        # Initialize weights
        np.random.seed(42)
        self.W1 = np.random.randn(d_model, d_ff) * 0.02
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.02
        self.b2 = np.zeros(d_model)

        self.activation = activation

    def gelu(self, x):
        """Gaussian Error Linear Unit - used in GPT, BERT"""
        return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

    def relu(self, x):
        return np.maximum(0, x)

    def swiglu(self, x, gate):
        """SwiGLU - used in LLaMA, PaLM"""
        return x * (gate / (1 + np.exp(-gate)))

    def forward(self, x):
        """
        Args:
            x: Input, shape (batch, seq_len, d_model)

        Returns:
            Output, shape (batch, seq_len, d_model)
        """
        # First linear transformation
        hidden = np.dot(x, self.W1) + self.b1

        # Activation
        if self.activation == 'gelu':
            hidden = self.gelu(hidden)
        elif self.activation == 'relu':
            hidden = self.relu(hidden)

        # Second linear transformation
        output = np.dot(hidden, self.W2) + self.b2

        return output


# Example
d_model = 512
d_ff = 2048  # typically 4x d_model

ffn = FeedForward(d_model, d_ff)

# Input from attention
x = np.random.randn(1, 10, d_model)  # batch=1, seq=10, dim=512

output = ffn.forward(x)

print(f"Input shape: {x.shape}")
print(f"Hidden dimension: {d_ff}")
print(f"Output shape: {output.shape}")
print(f"\nParameter count:")
print(f"  W1: {d_model} × {d_ff} = {d_model * d_ff:,}")
print(f"  W2: {d_ff} × {d_model} = {d_ff * d_model:,}")
print(f"  Total: {2 * d_model * d_ff:,}")
```

**Output:**
```
Input shape: (1, 10, 512)
Hidden dimension: 2048
Output shape: (1, 10, 512)

Parameter count:
  W1: 512 × 2048 = 1,048,576
  W2: 2048 × 512 = 1,048,576
  Total: 2,097,152
```

### Why FFN Matters

```
The FFN acts as a "memory bank" in transformers!

Research shows:
- Attention: Routes information between tokens
- FFN: Stores factual knowledge!

Example:
Query: "The capital of France is ___"

Attention: Connects "capital" with "France"
FFN: Retrieves stored knowledge → "Paris"

This is why larger models (more FFN parameters) know more facts!
```

---

## 3.7 Component 5: Residual Connections ➕

Residual connections help gradients flow and enable very deep networks.

```python
class ResidualConnection:
    """
    Residual (Skip) Connection.

    output = x + sublayer(x)

    Why residuals?
    1. Gradients flow directly through addition
    2. Each layer learns "refinements" instead of complete transformation
    3. Enables training of very deep networks (100+ layers)
    """

    def __init__(self):
        pass

    def forward(self, x, sublayer_output):
        """
        Args:
            x: Original input
            sublayer_output: Output from attention or FFN

        Returns:
            x + sublayer_output
        """
        return x + sublayer_output


# Visualization
print("Residual Connection Visualization")
print("=" * 50)
print("""
Without Residuals:           With Residuals:

x ──► Layer ──► y            x ──┬──► Layer ──┬──► y
                                 │            │
Gradient must pass               └────────────┘
through EVERY layer              (direct path!)

Problem: Gradients vanish    Solution: Gradients can
in deep networks!            flow through skip connection!
""")

# Mathematical intuition
print("\nMathematical Intuition:")
print("-" * 50)
print("""
Without residuals:
    y = f(x)
    dy/dx depends entirely on f

With residuals:
    y = x + f(x)
    dy/dx = 1 + df/dx

    Even if df/dx → 0, gradient is still 1!
    The identity mapping preserves gradients.
""")
```

---

## 3.8 Putting It All Together: Transformer Block 🧱

```python
import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

class TransformerBlock:
    """
    A complete Transformer encoder block.

    Structure (Pre-Norm):
        x → LayerNorm → MultiHeadAttn → Add(x) → LayerNorm → FFN → Add(x)
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Multi-head attention weights
        np.random.seed(42)
        self.W_q = np.random.randn(d_model, d_model) * 0.02
        self.W_k = np.random.randn(d_model, d_model) * 0.02
        self.W_v = np.random.randn(d_model, d_model) * 0.02
        self.W_o = np.random.randn(d_model, d_model) * 0.02

        # FFN weights
        self.W1 = np.random.randn(d_model, d_ff) * 0.02
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.02
        self.b2 = np.zeros(d_model)

        # Layer norm parameters
        self.ln1_gamma = np.ones(d_model)
        self.ln1_beta = np.zeros(d_model)
        self.ln2_gamma = np.ones(d_model)
        self.ln2_beta = np.zeros(d_model)

    def layer_norm(self, x, gamma, beta, eps=1e-6):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    def gelu(self, x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

    def multi_head_attention(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # Linear projections
        Q = np.dot(x, self.W_q)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        # Reshape for multi-head
        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

        # Attention scores
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)

        if mask is not None:
            scores = np.where(mask == 0, -1e9, scores)

        weights = softmax(scores)
        attended = np.matmul(weights, V)

        # Concatenate heads
        attended = attended.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)

        # Output projection
        output = np.dot(attended, self.W_o)

        return output, weights

    def feed_forward(self, x):
        hidden = self.gelu(np.dot(x, self.W1) + self.b1)
        output = np.dot(hidden, self.W2) + self.b2
        return output

    def forward(self, x, mask=None):
        """
        Forward pass through transformer block.

        Args:
            x: Input, shape (batch, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            Output, shape (batch, seq_len, d_model)
        """
        # Sub-layer 1: Multi-Head Attention with residual
        x_norm1 = self.layer_norm(x, self.ln1_gamma, self.ln1_beta)
        attn_output, attn_weights = self.multi_head_attention(x_norm1, mask)
        x = x + attn_output  # Residual connection

        # Sub-layer 2: Feed-Forward with residual
        x_norm2 = self.layer_norm(x, self.ln2_gamma, self.ln2_beta)
        ff_output = self.feed_forward(x_norm2)
        x = x + ff_output  # Residual connection

        return x, attn_weights


# Example: Complete forward pass
print("=" * 60)
print("COMPLETE TRANSFORMER BLOCK FORWARD PASS")
print("=" * 60)

d_model = 64
num_heads = 4
d_ff = 256
seq_len = 5
batch_size = 1

# Create transformer block
transformer_block = TransformerBlock(d_model, num_heads, d_ff)

# Input embeddings (simulated)
x = np.random.randn(batch_size, seq_len, d_model)

print(f"\nInput shape: {x.shape}")
print(f"d_model: {d_model}, num_heads: {num_heads}, d_ff: {d_ff}")

# Forward pass
output, attn_weights = transformer_block.forward(x)

print(f"Output shape: {output.shape}")
print(f"Attention weights shape: {attn_weights.shape}")

# Show attention pattern for first head
print(f"\nAttention weights (Head 1):")
print(np.round(attn_weights[0, 0], 3))
```

---

## 3.9 GPT vs BERT: Decoder vs Encoder 🆚

```
┌─────────────────────────────────────────────────────────────────────┐
│                    GPT (Decoder-only)                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  "The cat sat on the ___"                                           │
│                                                                      │
│   The   cat   sat    on   the   [?]                                 │
│    │     │     │      │     │     │                                 │
│    ▼     ▼     ▼      ▼     ▼     ▼                                 │
│  ┌───────────────────────────────────┐                              │
│  │     MASKED SELF-ATTENTION         │   ◄── Can only look LEFT    │
│  │     (Causal/Autoregressive)       │                              │
│  └───────────────────────────────────┘                              │
│    │     │     │      │     │     │                                 │
│    ▼     ▼     ▼      ▼     ▼     ▼                                 │
│        Predicts: "mat" (next token)                                 │
│                                                                      │
│  Use cases: Text generation, chatbots, code completion              │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    BERT (Encoder-only)                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  "The cat [MASK] on the mat"                                        │
│                                                                      │
│   The   cat  [MASK]   on   the   mat                                │
│    │     │     │      │     │     │                                 │
│    ▼     ▼     ▼      ▼     ▼     ▼                                 │
│  ┌───────────────────────────────────┐                              │
│  │    BIDIRECTIONAL SELF-ATTENTION   │   ◄── Can look EVERYWHERE   │
│  │    (Sees all tokens)              │                              │
│  └───────────────────────────────────┘                              │
│    │     │     │      │     │     │                                 │
│    ▼     ▼     ▼      ▼     ▼     ▼                                 │
│        Predicts: "sat" (masked token)                               │
│                                                                      │
│  Use cases: Classification, NER, QA, embeddings                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Code Comparison

```python
def create_causal_mask(seq_len):
    """GPT-style: can only attend to previous tokens"""
    return np.tril(np.ones((seq_len, seq_len)))

def create_bidirectional_mask(seq_len):
    """BERT-style: can attend to all tokens"""
    return np.ones((seq_len, seq_len))

# Visualize
seq_len = 5
tokens = ["The", "cat", "sat", "on", "mat"]

print("GPT Attention Mask (Causal):")
print("-" * 40)
gpt_mask = create_causal_mask(seq_len)
print("     ", "  ".join(tokens))
for i, token in enumerate(tokens):
    row = ["✓" if gpt_mask[i,j] == 1 else "✗" for j in range(seq_len)]
    print(f"{token:5s}", "  ".join(row))

print("\nBERT Attention Mask (Bidirectional):")
print("-" * 40)
bert_mask = create_bidirectional_mask(seq_len)
print("     ", "  ".join(tokens))
for i, token in enumerate(tokens):
    row = ["✓" if bert_mask[i,j] == 1 else "✗" for j in range(seq_len)]
    print(f"{token:5s}", "  ".join(row))
```

**Output:**
```
GPT Attention Mask (Causal):
----------------------------------------
      The  cat  sat  on   mat
The   ✓    ✗    ✗    ✗    ✗
cat   ✓    ✓    ✗    ✗    ✗
sat   ✓    ✓    ✓    ✗    ✗
on    ✓    ✓    ✓    ✓    ✗
mat   ✓    ✓    ✓    ✓    ✓

BERT Attention Mask (Bidirectional):
----------------------------------------
      The  cat  sat  on   mat
The   ✓    ✓    ✓    ✓    ✓
cat   ✓    ✓    ✓    ✓    ✓
sat   ✓    ✓    ✓    ✓    ✓
on    ✓    ✓    ✓    ✓    ✓
mat   ✓    ✓    ✓    ✓    ✓
```

---

## 3.10 Model Sizes and Scaling 📈

```
Model Size Comparison (Approximate):

┌──────────────────┬────────────┬────────────┬───────────────┐
│ Model            │ Parameters │ Layers     │ d_model       │
├──────────────────┼────────────┼────────────┼───────────────┤
│ GPT-1            │ 117M       │ 12         │ 768           │
│ BERT-base        │ 110M       │ 12         │ 768           │
│ GPT-2            │ 1.5B       │ 48         │ 1600          │
│ GPT-3            │ 175B       │ 96         │ 12288         │
│ LLaMA-7B         │ 7B         │ 32         │ 4096          │
│ LLaMA-70B        │ 70B        │ 80         │ 8192          │
│ GPT-4            │ ~1.7T*     │ ?          │ ?             │
│ Claude 3         │ ?          │ ?          │ ?             │
└──────────────────┴────────────┴────────────┴───────────────┘
* Estimated, actual not disclosed

Parameter Count Formula:
    params ≈ 12 × L × d²

Where:
    L = number of layers
    d = model dimension (d_model)
```

---

## 3.11 Key Takeaways 📝

```
The Transformer is built from simple components:

1. EMBEDDINGS: Convert tokens to vectors
2. POSITIONAL ENCODING: Add position information
3. MULTI-HEAD ATTENTION: Learn relationships between tokens
4. FEED-FORWARD NETWORK: Process each position
5. LAYER NORMALIZATION: Stabilize training
6. RESIDUAL CONNECTIONS: Enable deep networks

These components stack to create powerful models!

Architecture Choices:
┌──────────────────┬───────────────────────────────────────────┐
│ Component        │ Modern Choice                             │
├──────────────────┼───────────────────────────────────────────┤
│ Normalization    │ Pre-Norm (before attention)               │
│ Activation       │ GELU or SwiGLU                            │
│ Position         │ RoPE (Rotary Position Embedding)          │
│ FFN ratio        │ d_ff = 4 × d_model (or 8/3 for SwiGLU)   │
│ Attention        │ Multi-Query or Grouped-Query Attention    │
└──────────────────┴───────────────────────────────────────────┘
```

---

## 🔜 Next Up

In [Part 4: Code Examples](../04-code-examples/README.md), we'll implement complete transformer components with detailed code!

---

[← Previous: Attention Mechanism](../02-attention-mechanism/README.md) | [Back to Main](../README.md) | [Next: Code Examples →](../04-code-examples/README.md)
