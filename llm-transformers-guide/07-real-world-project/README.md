# Part 7: Real-World Project - Build Mini-GPT from Scratch

> A complete, working GPT implementation you can train and use.

## 🎯 Project Overview

In this project, we'll build a **fully functional GPT model** from scratch that can:
- Generate coherent text
- Learn patterns from any text corpus
- Be trained on your own data

## 📁 Project Structure

```
07-real-world-project/
├── README.md           # This file
├── src/
│   ├── model.py        # Complete GPT model
│   ├── tokenizer.py    # BPE tokenizer
│   ├── dataset.py      # Data loading
│   └── config.py       # Model configuration
├── train.py            # Training script
├── generate.py         # Text generation script
├── data/
│   └── sample.txt      # Sample training data
└── requirements.txt    # Dependencies
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model
python train.py --data data/sample.txt --epochs 10

# 3. Generate text
python generate.py --prompt "Once upon a time" --max_tokens 100
```

---

## 📦 Requirements

```
# requirements.txt
torch>=2.0.0
numpy>=1.21.0
tqdm>=4.65.0
```

---

## 🧠 The Model Architecture

Our Mini-GPT has these components:
1. **Token Embedding** - Converts tokens to vectors
2. **Position Embedding** - Adds position information
3. **Transformer Blocks** - Self-attention + FFN layers
4. **Output Head** - Predicts next token probabilities

```
Input Tokens: [Hello, world, !]
      ↓
┌─────────────────────┐
│  Token Embedding    │  → Learned vectors for each token
└─────────────────────┘
      ↓
┌─────────────────────┐
│ Position Embedding  │  → Add position information
└─────────────────────┘
      ↓
┌─────────────────────┐
│  Transformer Block  │  × N layers (e.g., 6)
│  - Layer Norm       │
│  - Self-Attention   │
│  - Layer Norm       │
│  - Feed Forward     │
└─────────────────────┘
      ↓
┌─────────────────────┐
│   Final Layer Norm  │
└─────────────────────┘
      ↓
┌─────────────────────┐
│    Output Head      │  → Logits over vocabulary
└─────────────────────┘
      ↓
Output: Probability distribution over next token
```

---

## 📝 Code Files

### 1. Configuration (`src/config.py`)

```python
from dataclasses import dataclass

@dataclass
class GPTConfig:
    """Configuration for Mini-GPT model."""

    # Model architecture
    vocab_size: int = 50257      # Vocabulary size
    block_size: int = 256        # Maximum sequence length
    n_layer: int = 6             # Number of transformer layers
    n_head: int = 6              # Number of attention heads
    n_embd: int = 384            # Embedding dimension

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    max_epochs: int = 10
    warmup_steps: int = 100

    # Regularization
    dropout: float = 0.1
    weight_decay: float = 0.1

    # Generation
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9

    @property
    def d_ff(self):
        """Feed-forward dimension (4x embedding dim)."""
        return 4 * self.n_embd
```

---

### 2. Model Implementation (`src/model.py`)

See the complete model implementation in the `src/model.py` file.

---

### 3. Training Script

See `train.py` for the complete training loop.

---

### 4. Generation Script

See `generate.py` for text generation.

---

## 🎓 Step-by-Step Implementation Guide

### Step 1: Understanding the Building Blocks

Each component builds on the previous:

```python
# 1. Single Attention Head
head_output = softmax(Q @ K.T / sqrt(d_k)) @ V

# 2. Multi-Head Attention
heads = [Attention(Q, K, V) for _ in range(n_heads)]
multi_head = Concat(heads) @ W_o

# 3. Transformer Block
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))

# 4. Full GPT
embeddings = TokenEmbed(tokens) + PosEmbed(positions)
for block in blocks:
    embeddings = block(embeddings)
logits = OutputHead(LayerNorm(embeddings))
```

### Step 2: Training Loop

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        logits, loss = model(input_ids, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Update learning rate
        scheduler.step()
```

### Step 3: Text Generation

```python
def generate(model, prompt, max_tokens):
    tokens = tokenize(prompt)

    for _ in range(max_tokens):
        # Get predictions
        logits = model(tokens)
        next_token_logits = logits[:, -1, :]

        # Sample next token
        probs = softmax(next_token_logits / temperature)
        next_token = sample(probs)

        # Append to sequence
        tokens = concat(tokens, next_token)

    return decode(tokens)
```

---

## 📊 Training Tips

### 1. Start Small

```python
# For testing, use tiny config
tiny_config = GPTConfig(
    vocab_size=1000,
    block_size=64,
    n_layer=2,
    n_head=2,
    n_embd=64
)
```

### 2. Monitor Loss

```
Good training looks like:
Epoch 1: Loss = 8.5 → 4.2
Epoch 2: Loss = 4.2 → 3.1
Epoch 3: Loss = 3.1 → 2.5
...
Final: Loss ≈ 1.5-2.0
```

### 3. Check for Overfitting

```python
# If validation loss increases while training loss decreases:
# → Add more dropout
# → Use smaller model
# → Add more training data
```

### 4. Learning Rate Schedule

```
                Learning Rate
                     ▲
    max_lr ─────────┐│ ╲
                    ││   ╲
                    ││     ╲
                    ││       ╲
    min_lr ─────────┼┼─────────╲───────
                    │
                    └──────────────────► Steps
                    warmup  decay
```

---

## 🧪 Experiments to Try

### 1. Train on Shakespeare

```python
# Download Shakespeare text
import urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "data/shakespeare.txt")

# Train
python train.py --data data/shakespeare.txt --epochs 20
```

### 2. Train on Code

```python
# Use Python code as training data
python train.py --data data/python_code.txt --epochs 15
```

### 3. Experiment with Size

```python
# Try different model sizes
sizes = {
    'tiny':   (2, 2, 64),    # 0.1M params
    'small':  (4, 4, 128),   # 1M params
    'medium': (6, 6, 384),   # 10M params
    'large':  (12, 12, 768), # 85M params
}
```

---

## 📈 Expected Results

### Training on Shakespeare (~1MB text)

```
Configuration:
- n_layer: 6
- n_head: 6
- n_embd: 384
- block_size: 256
- Training time: ~10 min on GPU

Sample generation after training:
─────────────────────────────────
Prompt: "To be or not to be"

Output: "To be or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles..."
─────────────────────────────────
```

### Training Loss Curve

```
Loss
  │
8 ┤ ●
  │  ●
6 ┤   ●
  │     ●
4 ┤       ●●
  │          ●●
2 ┤            ●●●●●●●●●●
  │
0 ┼───────────────────────►
  0    2    4    6    8   10  Epochs
```

---

## 🔧 Troubleshooting

### Problem: Loss doesn't decrease

```
Solutions:
1. Lower learning rate (try 1e-4 or 1e-5)
2. Check data loading (print samples)
3. Verify model is in training mode
4. Check for NaN values in gradients
```

### Problem: CUDA out of memory

```
Solutions:
1. Reduce batch_size
2. Reduce block_size
3. Use gradient accumulation
4. Use mixed precision (torch.cuda.amp)
```

### Problem: Generated text is garbage

```
Solutions:
1. Train for more epochs
2. Use more training data
3. Lower temperature for generation
4. Check tokenizer is working correctly
```

---

## 🎉 Congratulations!

You've built a GPT from scratch! You now understand:

- ✅ How attention works
- ✅ How transformers are structured
- ✅ How LLMs are trained
- ✅ How text generation works

### Next Steps

1. **Scale up**: Try training a larger model
2. **Fine-tune**: Adapt to a specific task
3. **Experiment**: Try different architectures
4. **Deploy**: Create an API for your model

---

## 📚 Resources

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [GPT-2 Paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [nanoGPT by Karpathy](https://github.com/karpathy/nanoGPT) - Excellent reference implementation
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

[← Previous: Training LLMs](../06-training-llms/README.md) | [Back to Main](../README.md)
