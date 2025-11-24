# Part 4: Hands-On Code Examples

> Complete, runnable implementations of transformer components.

## 🎯 Learning Goals

- Implement each transformer component from scratch
- Understand the data flow through the model
- Learn both NumPy and PyTorch implementations
- Build a complete GPT-style model step by step

---

## 4.1 Setup and Imports

```python
# For NumPy implementations
import numpy as np

# For PyTorch implementations (more practical)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. NumPy examples will still work.")

# Set seeds for reproducibility
np.random.seed(42)
if TORCH_AVAILABLE:
    torch.manual_seed(42)
```

---

## 4.2 NumPy Implementation: Complete Transformer

### 4.2.1 Helper Functions

```python
import numpy as np

def softmax(x, axis=-1):
    """Numerically stable softmax."""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def gelu(x):
    """Gaussian Error Linear Unit activation."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def layer_norm(x, gamma, beta, eps=1e-6):
    """Layer normalization."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta
```

### 4.2.2 Positional Encoding

```python
def create_positional_encoding(max_len, d_model):
    """
    Create sinusoidal positional encodings.

    Args:
        max_len: Maximum sequence length
        d_model: Model dimension

    Returns:
        Positional encoding matrix of shape (max_len, d_model)
    """
    position = np.arange(max_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    pe = np.zeros((max_len, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)

    return pe

# Test
pe = create_positional_encoding(100, 64)
print(f"Positional encoding shape: {pe.shape}")
print(f"Position 0: {pe[0, :8].round(3)}")
print(f"Position 1: {pe[1, :8].round(3)}")
```

### 4.2.3 Multi-Head Attention

```python
class MultiHeadAttentionNumPy:
    """
    Multi-Head Attention implemented in pure NumPy.

    This is for educational purposes - for real usage, use PyTorch/TensorFlow.
    """

    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Initialize weights (Xavier initialization)
        scale = np.sqrt(2.0 / (d_model + d_model))
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def forward(self, x, mask=None):
        """
        Forward pass.

        Args:
            x: Input of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            output: Attended output of shape (batch_size, seq_len, d_model)
            weights: Attention weights of shape (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # Project Q, K, V
        Q = x @ self.W_q  # (batch, seq, d_model)
        K = x @ self.W_k
        V = x @ self.W_v

        # Reshape to (batch, num_heads, seq, d_k)
        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

        # Compute attention scores
        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)

        # Apply mask
        if mask is not None:
            scores = np.where(mask == 0, -1e9, scores)

        # Softmax
        weights = softmax(scores, axis=-1)

        # Apply attention to values
        attended = weights @ V  # (batch, heads, seq, d_k)

        # Concatenate heads
        attended = attended.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)

        # Final projection
        output = attended @ self.W_o

        return output, weights


# Test Multi-Head Attention
print("=" * 60)
print("Testing Multi-Head Attention (NumPy)")
print("=" * 60)

batch_size = 2
seq_len = 5
d_model = 64
num_heads = 4

mha = MultiHeadAttentionNumPy(d_model, num_heads)
x = np.random.randn(batch_size, seq_len, d_model)

# Create causal mask
causal_mask = np.tril(np.ones((seq_len, seq_len)))[np.newaxis, np.newaxis, :, :]

output, weights = mha.forward(x, mask=causal_mask)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Attention weights shape: {weights.shape}")
print(f"\nAttention pattern (batch 0, head 0):")
print(weights[0, 0].round(3))
```

### 4.2.4 Feed-Forward Network

```python
class FeedForwardNumPy:
    """Feed-Forward Network in NumPy."""

    def __init__(self, d_model, d_ff):
        scale = np.sqrt(2.0 / (d_model + d_ff))
        self.W1 = np.random.randn(d_model, d_ff) * scale
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * scale
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        """Forward pass with GELU activation."""
        hidden = gelu(x @ self.W1 + self.b1)
        output = hidden @ self.W2 + self.b2
        return output


# Test Feed-Forward
print("\n" + "=" * 60)
print("Testing Feed-Forward Network (NumPy)")
print("=" * 60)

d_ff = 256  # Usually 4 * d_model
ffn = FeedForwardNumPy(d_model, d_ff)

ff_output = ffn.forward(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {ff_output.shape}")
```

### 4.2.5 Complete Transformer Block

```python
class TransformerBlockNumPy:
    """Complete Transformer Block in NumPy."""

    def __init__(self, d_model, num_heads, d_ff):
        self.attention = MultiHeadAttentionNumPy(d_model, num_heads)
        self.ffn = FeedForwardNumPy(d_model, d_ff)

        # Layer norm parameters
        self.ln1_gamma = np.ones(d_model)
        self.ln1_beta = np.zeros(d_model)
        self.ln2_gamma = np.ones(d_model)
        self.ln2_beta = np.zeros(d_model)

    def forward(self, x, mask=None):
        """
        Forward pass (Pre-Norm style).

        x → LN → Attention → Add → LN → FFN → Add
        """
        # Attention sub-layer
        x_norm = layer_norm(x, self.ln1_gamma, self.ln1_beta)
        attn_output, attn_weights = self.attention.forward(x_norm, mask)
        x = x + attn_output  # Residual

        # FFN sub-layer
        x_norm = layer_norm(x, self.ln2_gamma, self.ln2_beta)
        ff_output = self.ffn.forward(x_norm)
        x = x + ff_output  # Residual

        return x, attn_weights


# Test Transformer Block
print("\n" + "=" * 60)
print("Testing Complete Transformer Block (NumPy)")
print("=" * 60)

block = TransformerBlockNumPy(d_model, num_heads, d_ff)
block_output, block_weights = block.forward(x, mask=causal_mask)

print(f"Input shape: {x.shape}")
print(f"Output shape: {block_output.shape}")
print(f"Input and output have same shape: {x.shape == block_output.shape}")
```

---

## 4.3 PyTorch Implementation: Production-Ready Code

### 4.3.1 Multi-Head Attention

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention in PyTorch.

    This is a clean, efficient implementation suitable for production.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Combined QKV projection for efficiency
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Attention mask (1 for positions to attend, 0 for masked)

        Returns:
            output: Shape (batch_size, seq_len, d_model)
            attention_weights: Shape (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # Project Q, K, V in one operation
        qkv = self.qkv_proj(x)  # (batch, seq, 3 * d_model)

        # Split into Q, K, V
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Apply mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        attended = torch.matmul(attention_weights, V)

        # Reshape and project output
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        output = self.out_proj(attended)

        return output, attention_weights


# Test PyTorch Multi-Head Attention
print("=" * 60)
print("Testing Multi-Head Attention (PyTorch)")
print("=" * 60)

mha_torch = MultiHeadAttention(d_model=64, num_heads=4)
x_torch = torch.randn(2, 5, 64)

# Create causal mask
seq_len = 5
causal_mask_torch = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)

output_torch, weights_torch = mha_torch(x_torch, mask=causal_mask_torch)

print(f"Input shape: {x_torch.shape}")
print(f"Output shape: {output_torch.shape}")
print(f"Weights shape: {weights_torch.shape}")
```

### 4.3.2 Feed-Forward Network with SwiGLU

```python
class FeedForward(nn.Module):
    """
    Feed-Forward Network with optional SwiGLU activation.

    Standard: FFN(x) = GELU(xW1 + b1)W2 + b2
    SwiGLU:   FFN(x) = (Swish(xW1) ⊙ xV)W2  (no bias, used in LLaMA)
    """

    def __init__(self, d_model: int, d_ff: int = None, use_swiglu: bool = False, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.use_swiglu = use_swiglu

        if use_swiglu:
            # SwiGLU uses 2/3 of the FFN dimension for each gate
            self.w1 = nn.Linear(d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
            self.w3 = nn.Linear(d_model, d_ff, bias=False)  # gate
        else:
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            # SwiGLU: Swish(xW1) ⊙ (xW3)
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        else:
            # Standard: GELU(xW1 + b1)W2 + b2
            return self.fc2(self.dropout(F.gelu(self.fc1(x))))


# Test Feed-Forward
print("\n" + "=" * 60)
print("Testing Feed-Forward Network (PyTorch)")
print("=" * 60)

ffn_standard = FeedForward(d_model=64, d_ff=256, use_swiglu=False)
ffn_swiglu = FeedForward(d_model=64, d_ff=256, use_swiglu=True)

ff_out_standard = ffn_standard(x_torch)
ff_out_swiglu = ffn_swiglu(x_torch)

print(f"Standard FFN output shape: {ff_out_standard.shape}")
print(f"SwiGLU FFN output shape: {ff_out_swiglu.shape}")
print(f"Standard FFN params: {sum(p.numel() for p in ffn_standard.parameters()):,}")
print(f"SwiGLU FFN params: {sum(p.numel() for p in ffn_swiglu.parameters()):,}")
```

### 4.3.3 Rotary Position Embedding (RoPE)

```python
class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Used in LLaMA, GPT-NeoX, and many modern models.
    Better extrapolation to longer sequences than absolute positional encoding.
    """

    def __init__(self, d_model: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Calculate frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer('inv_freq', inv_freq)

        # Pre-compute sin and cos
        self._precompute_sin_cos(max_seq_len)

    def _precompute_sin_cos(self, seq_len: int):
        positions = torch.arange(seq_len)
        freqs = torch.outer(positions, self.inv_freq)

        # Create rotation matrix components
        self.register_buffer('sin', freqs.sin())
        self.register_buffer('cos', freqs.cos())

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half the dimensions."""
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor = None):
        """
        Apply rotary embeddings to queries and keys.

        Args:
            q: Queries of shape (batch, heads, seq_len, d_k)
            k: Keys of shape (batch, heads, seq_len, d_k)
            positions: Optional position indices

        Returns:
            Rotated q and k with same shapes
        """
        seq_len = q.shape[2]

        if positions is None:
            positions = torch.arange(seq_len, device=q.device)

        sin = self.sin[positions].unsqueeze(0).unsqueeze(0)  # (1, 1, seq, d_k/2)
        cos = self.cos[positions].unsqueeze(0).unsqueeze(0)

        # Expand to match q, k dimensions
        sin = sin.repeat(1, 1, 1, 2)  # (1, 1, seq, d_k)
        cos = cos.repeat(1, 1, 1, 2)

        # Apply rotation
        q_rotated = q * cos + self._rotate_half(q) * sin
        k_rotated = k * cos + self._rotate_half(k) * sin

        return q_rotated, k_rotated


# Test RoPE
print("\n" + "=" * 60)
print("Testing Rotary Position Embedding (RoPE)")
print("=" * 60)

rope = RotaryPositionEmbedding(d_model=64)

# Dummy Q and K
q = torch.randn(2, 4, 10, 64)  # (batch, heads, seq, d_k)
k = torch.randn(2, 4, 10, 64)

q_rot, k_rot = rope(q, k)

print(f"Q shape: {q.shape} → {q_rot.shape}")
print(f"K shape: {k.shape} → {k_rot.shape}")
print(f"Shapes preserved: {q.shape == q_rot.shape and k.shape == k_rot.shape}")
```

### 4.3.4 Complete Transformer Block

```python
class TransformerBlock(nn.Module):
    """
    Complete Transformer Block (GPT-style, decoder-only).

    Uses Pre-Norm architecture:
        x → LN → Attention → Add → LN → FFN → Add
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = None,
        dropout: float = 0.1,
        use_swiglu: bool = False
    ):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, use_swiglu, dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        Forward pass.

        Args:
            x: Input of shape (batch_size, seq_len, d_model)
            mask: Attention mask

        Returns:
            output: Shape (batch_size, seq_len, d_model)
            attention_weights: Attention weights for visualization
        """
        # Attention sub-layer
        residual = x
        x = self.ln1(x)
        x, attn_weights = self.attention(x, mask)
        x = self.dropout(x)
        x = residual + x

        # FFN sub-layer
        residual = x
        x = self.ln2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        x = residual + x

        return x, attn_weights


# Test Transformer Block
print("\n" + "=" * 60)
print("Testing Complete Transformer Block (PyTorch)")
print("=" * 60)

block_torch = TransformerBlock(
    d_model=64,
    num_heads=4,
    d_ff=256,
    dropout=0.1,
    use_swiglu=False
)

block_out, block_attn = block_torch(x_torch, mask=causal_mask_torch)

print(f"Input shape: {x_torch.shape}")
print(f"Output shape: {block_out.shape}")
print(f"Attention weights shape: {block_attn.shape}")
print(f"\nBlock parameters: {sum(p.numel() for p in block_torch.parameters()):,}")
```

### 4.3.5 Complete GPT-Style Model

```python
class GPTModel(nn.Module):
    """
    Complete GPT-style transformer model.

    This is a simplified but functional GPT implementation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = None,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        use_swiglu: bool = False
    ):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout, use_swiglu)
            for _ in range(num_layers)
        ])

        # Final layer norm and output projection
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (optional but common)
        self.token_embedding.weight = self.lm_head.weight

        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor = None):
        """
        Forward pass.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            targets: Target token IDs for computing loss

        Returns:
            logits: Output logits of shape (batch_size, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        assert seq_len <= self.max_seq_len, f"Sequence length {seq_len} > max {self.max_seq_len}"

        # Get embeddings
        positions = torch.arange(seq_len, device=device)
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)

        x = self.dropout(token_emb + pos_emb)

        # Create causal mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq, seq)

        # Forward through transformer blocks
        all_attention_weights = []
        for block in self.blocks:
            x, attn_weights = block(x, mask=causal_mask)
            all_attention_weights.append(attn_weights)

        # Final layer norm and output projection
        x = self.ln_final(x)
        logits = self.lm_head(x)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # Ignore padding
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None
    ):
        """
        Generate text autoregressively.

        Args:
            input_ids: Starting token IDs
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Keep only top-k tokens
            top_p: Nucleus sampling threshold

        Returns:
            Generated token IDs
        """
        for _ in range(max_new_tokens):
            # Crop to max_seq_len if needed
            idx_cond = input_ids if input_ids.size(1) <= self.max_seq_len else input_ids[:, -self.max_seq_len:]

            # Get predictions
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids


# Test Complete GPT Model
print("\n" + "=" * 60)
print("Testing Complete GPT Model (PyTorch)")
print("=" * 60)

model = GPTModel(
    vocab_size=10000,
    d_model=256,
    num_heads=4,
    num_layers=4,
    d_ff=1024,
    max_seq_len=512,
    dropout=0.1
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# Test forward pass
input_ids = torch.randint(0, 10000, (2, 20))  # batch=2, seq=20
targets = torch.randint(0, 10000, (2, 20))

logits, loss = model(input_ids, targets)

print(f"\nInput shape: {input_ids.shape}")
print(f"Logits shape: {logits.shape}")
print(f"Loss: {loss.item():.4f}")

# Test generation
print("\nTesting generation...")
start_tokens = torch.randint(0, 10000, (1, 5))
generated = model.generate(start_tokens, max_new_tokens=10, temperature=0.8, top_k=50)
print(f"Input tokens: {start_tokens.shape[1]}")
print(f"Generated tokens: {generated.shape[1]}")
```

---

## 4.4 Attention Visualization

```python
import matplotlib.pyplot as plt
import numpy as np

def visualize_attention(attention_weights, tokens, layer=0, head=0):
    """
    Visualize attention weights as a heatmap.

    Args:
        attention_weights: List of attention weights per layer
        tokens: List of token strings
        layer: Which layer to visualize
        head: Which head to visualize
    """
    # Get attention for specified layer and head
    attn = attention_weights[layer][0, head].detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(attn, cmap='Blues')

    # Set tick labels
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha='right')
    ax.set_yticklabels(tokens)

    # Add colorbar
    plt.colorbar(im)

    ax.set_xlabel('Key Tokens')
    ax.set_ylabel('Query Tokens')
    ax.set_title(f'Attention Weights (Layer {layer}, Head {head})')

    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=150)
    print("Saved attention_visualization.png")

# Example usage (commented out as it requires actual model output)
# tokens = ["The", "cat", "sat", "on", "the", "mat"]
# visualize_attention(all_attention_weights, tokens, layer=0, head=0)

print("\n" + "=" * 60)
print("Attention Visualization Example")
print("=" * 60)
print("""
To visualize attention:

1. Run forward pass and collect attention weights
2. Call visualize_attention(weights, tokens, layer, head)
3. Check the saved PNG file

Example pattern for "The cat sat on the mat":

Query\\Key   The   cat   sat   on    the   mat
The        0.8   0.0   0.0   0.0   0.0   0.0   (can only see itself)
cat        0.3   0.7   0.0   0.0   0.0   0.0   (attends to "The" and itself)
sat        0.1   0.4   0.5   0.0   0.0   0.0   (attends to "cat" most)
on         0.1   0.1   0.2   0.6   0.0   0.0
the        0.1   0.1   0.1   0.2   0.5   0.0
mat        0.0   0.3   0.1   0.2   0.2   0.2   (attends to "cat" and "mat")
""")
```

---

## 4.5 Key Takeaways 📝

```
Implementation Highlights:

1. ATTENTION
   - Q, K, V projections enable flexible matching
   - Scaling by √d_k prevents gradient issues
   - Multi-head allows parallel attention patterns

2. ARCHITECTURE
   - Pre-norm is more stable than post-norm
   - Residual connections enable deep networks
   - Weight tying reduces parameters

3. GENERATION
   - Temperature controls randomness
   - Top-k limits vocabulary choices
   - Top-p (nucleus) adapts to probability mass

4. EFFICIENCY
   - Combined QKV projection saves computation
   - SwiGLU often outperforms GELU
   - RoPE enables longer context

Parameter Count Formula:
   params ≈ 12 × L × d²
   where L = layers, d = d_model
```

---

## 🔜 Next Up

In [Part 5: Tokenization & Embeddings](../05-tokenization-embeddings/README.md), we'll learn how text becomes numbers!

---

[← Previous: Architecture](../03-transformer-architecture/README.md) | [Back to Main](../README.md) | [Next: Tokenization →](../05-tokenization-embeddings/README.md)
