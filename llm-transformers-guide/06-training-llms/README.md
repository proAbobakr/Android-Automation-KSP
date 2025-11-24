# Part 6: Training Large Language Models

> How billions of parameters learn to understand and generate language.

## 🎯 Learning Goals

- Understand the training objectives for LLMs
- Learn about pre-training vs fine-tuning
- Understand loss functions and optimization
- Learn about data preparation
- Understand scaling laws and compute requirements

---

## 6.1 The Training Objective 🎯

### Causal Language Modeling (GPT-style)

```
Objective: Predict the next token given all previous tokens

Training example: "The cat sat on the mat"

Step 1: Input "The" → Predict "cat"
Step 2: Input "The cat" → Predict "sat"
Step 3: Input "The cat sat" → Predict "on"
Step 4: Input "The cat sat on" → Predict "the"
Step 5: Input "The cat sat on the" → Predict "mat"

Loss = -log(P(correct_token | previous_tokens))
```

### Implementation

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def causal_language_modeling_loss(logits, targets, ignore_index=-100):
    """
    Compute cross-entropy loss for next token prediction.

    Args:
        logits: Model output, shape (batch, seq_len, vocab_size)
        targets: Target token IDs, shape (batch, seq_len)
        ignore_index: Index to ignore in loss (e.g., padding)

    Returns:
        Scalar loss value
    """
    # Reshape for cross_entropy
    batch_size, seq_len, vocab_size = logits.shape

    # Shift: predict token i+1 from position i
    shift_logits = logits[:, :-1, :].contiguous()  # (batch, seq-1, vocab)
    shift_labels = targets[:, 1:].contiguous()      # (batch, seq-1)

    # Flatten
    shift_logits = shift_logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)

    # Compute loss
    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index)

    return loss


# Example
print("=" * 60)
print("Causal Language Modeling Loss Example")
print("=" * 60)

vocab_size = 1000
batch_size = 2
seq_len = 10

# Random model outputs and targets
logits = torch.randn(batch_size, seq_len, vocab_size)
targets = torch.randint(0, vocab_size, (batch_size, seq_len))

loss = causal_language_modeling_loss(logits, targets)
print(f"Logits shape: {logits.shape}")
print(f"Targets shape: {targets.shape}")
print(f"Loss: {loss.item():.4f}")
print(f"Perplexity: {torch.exp(loss).item():.2f}")
```

### Masked Language Modeling (BERT-style)

```python
def masked_language_modeling_loss(logits, targets, mask_positions):
    """
    Compute loss only on masked positions (BERT-style).

    Args:
        logits: Model output, shape (batch, seq_len, vocab_size)
        targets: Original token IDs, shape (batch, seq_len)
        mask_positions: Boolean mask, True for masked positions

    Returns:
        Scalar loss value
    """
    # Only compute loss on masked positions
    masked_logits = logits[mask_positions]  # (num_masked, vocab_size)
    masked_targets = targets[mask_positions]  # (num_masked,)

    loss = F.cross_entropy(masked_logits, masked_targets)

    return loss


print("\n" + "=" * 60)
print("Masked Language Modeling (BERT-style)")
print("=" * 60)

print("""
BERT Training:
1. Take sentence: "The cat sat on the mat"
2. Mask 15% of tokens: "The [MASK] sat on the [MASK]"
3. Predict original tokens at masked positions
4. Loss only computed on masked tokens

Masking strategy (for each selected token):
- 80%: Replace with [MASK]
- 10%: Replace with random token
- 10%: Keep original (but still predict)
""")
```

---

## 6.2 The Training Loop 🔄

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class SimpleTrainingLoop:
    """
    A simple but complete training loop for LLMs.
    """

    def __init__(self, model, learning_rate=3e-4, warmup_steps=1000):
        self.model = model
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.1
        )
        self.warmup_steps = warmup_steps
        self.step = 0

    def get_lr(self):
        """Learning rate with warmup and cosine decay."""
        if self.step < self.warmup_steps:
            # Linear warmup
            return self.optimizer.defaults['lr'] * self.step / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            return self.optimizer.defaults['lr'] * 0.5 * (1 + np.cos(np.pi * progress))

    def train_step(self, batch):
        """Single training step."""
        self.model.train()

        # Get inputs and targets
        input_ids = batch['input_ids']
        targets = batch['targets']

        # Forward pass
        logits, loss = self.model(input_ids, targets)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (important for stability!)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        # Update weights
        self.optimizer.step()

        # Update learning rate
        self.step += 1
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.get_lr()

        return loss.item()

    def train_epoch(self, dataloader):
        """Train for one epoch."""
        total_loss = 0
        num_batches = 0

        for batch in dataloader:
            loss = self.train_step(batch)
            total_loss += loss
            num_batches += 1

            if num_batches % 100 == 0:
                avg_loss = total_loss / num_batches
                print(f"  Step {self.step}: Loss = {avg_loss:.4f}, LR = {self.get_lr():.2e}")

        return total_loss / num_batches


print("=" * 60)
print("Training Loop Components")
print("=" * 60)
print("""
Key Components:

1. OPTIMIZER: AdamW
   - Adam with proper weight decay
   - Betas: (0.9, 0.95) - momentum parameters
   - Weight decay: 0.1 - regularization

2. LEARNING RATE SCHEDULE:
   - Warmup: Gradually increase LR at start
   - Decay: Cosine or linear decrease

3. GRADIENT CLIPPING:
   - Prevents exploding gradients
   - Max norm typically 1.0

4. BATCH SIZE:
   - Larger = more stable, but needs more memory
   - Use gradient accumulation for effective large batches
""")
```

### Gradient Accumulation

```python
def train_with_gradient_accumulation(model, dataloader, accumulation_steps=8):
    """
    Train with gradient accumulation to simulate larger batch sizes.

    If batch_size=4 and accumulation_steps=8,
    effective batch_size = 4 * 8 = 32
    """
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    accumulated_loss = 0

    for i, batch in enumerate(dataloader):
        input_ids = batch['input_ids']
        targets = batch['targets']

        # Forward pass
        logits, loss = model(input_ids, targets)

        # Scale loss by accumulation steps
        loss = loss / accumulation_steps

        # Backward pass (gradients accumulate)
        loss.backward()

        accumulated_loss += loss.item()

        # Only update weights every accumulation_steps
        if (i + 1) % accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights
            optimizer.step()

            # Clear gradients
            optimizer.zero_grad()

            print(f"Step {(i + 1) // accumulation_steps}: Loss = {accumulated_loss:.4f}")
            accumulated_loss = 0


print("\n" + "=" * 60)
print("Gradient Accumulation")
print("=" * 60)
print("""
Problem: Want batch_size=128, but GPU only fits batch_size=8

Solution: Gradient Accumulation
- Run 16 forward/backward passes with batch_size=8
- Accumulate gradients
- Update weights once

Effective batch size = 8 × 16 = 128

This is how large models are trained on limited hardware!
""")
```

---

## 6.3 Data Preparation 📚

### Dataset Format

```python
class TextDataset(torch.utils.data.Dataset):
    """
    Simple dataset for language modeling.
    """

    def __init__(self, texts, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        for text in texts:
            # Tokenize
            tokens = tokenizer.encode(text)

            # Split into chunks of max_length
            for i in range(0, len(tokens), max_length):
                chunk = tokens[i:i + max_length]
                if len(chunk) > 1:  # Need at least 2 tokens
                    self.examples.append(chunk)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens = self.examples[idx]

        # Pad to max_length
        padding_length = self.max_length - len(tokens)
        input_ids = tokens + [0] * padding_length  # 0 = padding token

        # For causal LM, targets = inputs shifted left
        # We use -100 for padding (ignored in loss)
        targets = tokens[1:] + [-100] * (padding_length + 1)

        return {
            'input_ids': torch.tensor(input_ids[:-1]),
            'targets': torch.tensor(targets)
        }


print("=" * 60)
print("Data Preparation for LLM Training")
print("=" * 60)
print("""
Data Processing Pipeline:

1. COLLECTION
   - Web scraping (Common Crawl, etc.)
   - Books, Wikipedia, code repositories
   - Quality filtering

2. CLEANING
   - Remove duplicates
   - Filter low-quality content
   - Handle special characters

3. TOKENIZATION
   - Apply trained tokenizer
   - Add special tokens

4. CHUNKING
   - Split into context_length chunks
   - Handle document boundaries

5. SHUFFLING
   - Random order for training
   - Often done at multiple levels

Example data sizes:
- GPT-2:     ~40 GB of text
- GPT-3:     ~570 GB of text (300B tokens)
- LLaMA:     ~1.4 TB of text (1.4T tokens)
- GPT-4:     Unknown (estimated 13T+ tokens)
""")
```

### Data Quality Matters!

```python
print("\n" + "=" * 60)
print("Data Quality Considerations")
print("=" * 60)
print("""
Quality Filters Applied:

1. DEDUPLICATION
   - Exact match removal
   - Near-duplicate detection (MinHash)
   - URL-based deduplication

2. LANGUAGE FILTERING
   - Detect and filter by language
   - FastText language ID

3. CONTENT FILTERING
   - Remove toxic/harmful content
   - Remove personal information
   - NSFW filtering

4. QUALITY SCORING
   - Perplexity-based filtering
   - Heuristic quality scores:
     * Word count
     * Punctuation ratio
     * Capitalization
     * Stop word ratio

5. DATA MIXING
   - Combine multiple sources
   - Careful ratio tuning
   - Example LLaMA mix:
       Web:        67%
       Code:       4.5%
       Wikipedia:  4.5%
       Books:      4.5%
       ArXiv:      2.5%
       StackExch:  2%
       Other:      15%
""")
```

---

## 6.4 Scaling Laws 📈

```python
print("=" * 60)
print("Scaling Laws for LLMs")
print("=" * 60)
print("""
The Chinchilla Scaling Law:

For compute-optimal training:
    N ≈ D / 20

Where:
    N = Number of parameters
    D = Number of training tokens

This means:
- 1B params → ~20B tokens
- 7B params → ~140B tokens
- 70B params → ~1.4T tokens

The "Chinchilla" insight: Many models were trained on too few tokens!
- GPT-3 (175B params) trained on 300B tokens → undertrained
- Chinchilla (70B params) trained on 1.4T tokens → same performance, smaller

Loss Scaling:

L(N, D) ≈ (N_c/N)^α + (D_c/D)^β + L_∞

Where:
- L = Loss
- N = Parameters
- D = Tokens
- α ≈ 0.34, β ≈ 0.28
- L_∞ = Irreducible loss
""")

# Visualize scaling
import numpy as np

def compute_loss(params_billions, tokens_billions):
    """Approximate loss based on scaling laws."""
    # Simplified scaling law
    N_c = 8.8e13  # constant
    D_c = 5.4e13  # constant
    alpha = 0.34
    beta = 0.28
    L_inf = 1.69  # irreducible loss

    N = params_billions * 1e9
    D = tokens_billions * 1e9

    loss = (N_c/N)**alpha + (D_c/D)**beta + L_inf
    return loss

print("\n📊 Loss vs Model Size (at 300B tokens):")
print("-" * 40)
for params in [1, 7, 13, 70, 175]:
    loss = compute_loss(params, 300)
    print(f"{params:4d}B params: Loss = {loss:.3f}")

print("\n📊 Loss vs Training Tokens (at 7B params):")
print("-" * 40)
for tokens in [50, 100, 300, 500, 1000, 2000]:
    loss = compute_loss(7, tokens)
    print(f"{tokens:4d}B tokens: Loss = {loss:.3f}")
```

---

## 6.5 Compute Requirements 💻

```python
print("=" * 60)
print("Compute Requirements")
print("=" * 60)
print("""
Training Compute Formula:

FLOPs ≈ 6 × N × D

Where:
- N = Number of parameters
- D = Number of training tokens
- 6 = approximate multiplier (forward + backward)

Example: GPT-3 (175B params, 300B tokens)
FLOPs = 6 × 175B × 300B = 3.15 × 10²³

GPU Hours Estimation:
- A100 GPU: ~312 TFLOPS (FP16)
- Time = FLOPs / (GPU_FLOPS × efficiency)
- efficiency ≈ 0.3-0.5 typically

GPT-3 training estimate:
- Time = 3.15×10²³ / (312×10¹² × 0.4)
- Time ≈ 2.5 × 10⁶ GPU-hours
- With 1000 GPUs: ~100 days
""")

def estimate_training_time(params_billions, tokens_billions, num_gpus, gpu_tflops=312, efficiency=0.4):
    """Estimate training time in days."""
    flops = 6 * params_billions * 1e9 * tokens_billions * 1e9
    gpu_flops_per_second = gpu_tflops * 1e12 * efficiency
    total_gpu_seconds = flops / gpu_flops_per_second
    total_gpu_hours = total_gpu_seconds / 3600
    days = total_gpu_hours / num_gpus / 24
    return days, total_gpu_hours

print("\n📊 Training Time Estimates:")
print("-" * 60)

models = [
    ("GPT-2", 1.5, 40, 8),
    ("LLaMA-7B", 7, 1000, 2048),
    ("LLaMA-70B", 70, 1400, 2048),
    ("GPT-3", 175, 300, 10000),
]

for name, params, tokens, gpus in models:
    days, gpu_hours = estimate_training_time(params, tokens, gpus)
    print(f"{name:15s}: {params:4.0f}B params, {tokens:4.0f}B tokens")
    print(f"                 → {days:.1f} days on {gpus} A100s ({gpu_hours/1e6:.2f}M GPU-hours)")
```

### Cost Estimation

```python
print("\n" + "=" * 60)
print("Training Cost Estimates")
print("=" * 60)
print("""
Cloud GPU Pricing (approximate):
- A100 (80GB): ~$2-4/hour
- H100 (80GB): ~$3-5/hour

Training Cost Formula:
    Cost = GPU_hours × $/hour

Example estimates (A100 at $3/hour):

┌────────────────┬──────────────┬────────────────┐
│ Model          │ GPU Hours    │ Cost           │
├────────────────┼──────────────┼────────────────┤
│ GPT-2 (1.5B)   │ ~10K         │ ~$30K          │
│ LLaMA-7B       │ ~80K         │ ~$240K         │
│ LLaMA-70B      │ ~1.7M        │ ~$5M           │
│ GPT-3 (175B)   │ ~2.5M        │ ~$7-12M        │
│ GPT-4 (est.)   │ ~50-100M     │ ~$100M+        │
└────────────────┴──────────────┴────────────────┘

Note: These are rough estimates. Actual costs depend on:
- Hardware efficiency
- Cluster utilization
- Experiment iterations
- Data preprocessing
- Evaluation runs
""")
```

---

## 6.6 Pre-training vs Fine-tuning 🔧

```python
print("=" * 60)
print("Pre-training vs Fine-tuning")
print("=" * 60)
print("""
┌─────────────────────────────────────────────────────────────────────┐
│                    TWO-STAGE TRAINING PARADIGM                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  STAGE 1: PRE-TRAINING                                              │
│  ─────────────────────                                              │
│  • Train on massive text corpus                                      │
│  • Learn general language understanding                              │
│  • Self-supervised (next token prediction)                           │
│  • Expensive! (millions of $$$)                                      │
│  • Done once by large organizations                                  │
│                                                                      │
│              ↓ Transfer learning ↓                                   │
│                                                                      │
│  STAGE 2: FINE-TUNING                                               │
│  ────────────────────                                               │
│  • Adapt to specific task                                            │
│  • Use labeled data                                                  │
│  • Much smaller dataset                                              │
│  • Relatively cheap                                                  │
│  • Anyone can do it!                                                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
""")
```

### Fine-tuning Methods

```python
print("\n" + "=" * 60)
print("Fine-tuning Methods Comparison")
print("=" * 60)
print("""
1. FULL FINE-TUNING
   ─────────────────
   • Update ALL parameters
   • Best performance
   • Most expensive
   • Risk of catastrophic forgetting

   Example:
   for param in model.parameters():
       param.requires_grad = True

2. LORA (Low-Rank Adaptation)
   ──────────────────────────
   • Only train small adapter matrices
   • ~0.1% of parameters
   • Very efficient!
   • Near full fine-tuning performance

   W_new = W_original + A @ B
   where A: (d, r), B: (r, d), r << d

3. PREFIX TUNING
   ──────────────
   • Add trainable "prefix" tokens
   • Original model frozen
   • Lightweight

4. PROMPT TUNING
   ──────────────
   • Learn soft prompts
   • Very lightweight
   • Good for specific tasks

5. RLHF (Reinforcement Learning from Human Feedback)
   ────────────────────────────────────────────────
   • Train reward model from human preferences
   • Use PPO to fine-tune LLM
   • Used for ChatGPT, Claude, etc.
""")
```

### LoRA Implementation

```python
import torch
import torch.nn as nn

class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation layer.

    Instead of updating W directly:
        W_new = W_original + A @ B

    Where:
        A: (in_features, rank)
        B: (rank, out_features)
        rank << min(in_features, out_features)
    """

    def __init__(self, original_layer, rank=8, alpha=16):
        super().__init__()
        self.original_layer = original_layer

        # Freeze original weights
        for param in original_layer.parameters():
            param.requires_grad = False

        # Get dimensions
        in_features = original_layer.in_features
        out_features = original_layer.out_features

        # LoRA matrices
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

        # Scaling factor
        self.scaling = alpha / rank

    def forward(self, x):
        # Original forward pass
        original_output = self.original_layer(x)

        # LoRA addition
        lora_output = (x @ self.lora_A @ self.lora_B) * self.scaling

        return original_output + lora_output


# Example: Adding LoRA to attention layers
def add_lora_to_model(model, rank=8):
    """Add LoRA adapters to all query and value projections."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if 'q_proj' in name or 'v_proj' in name:
                lora_layer = LoRALayer(module, rank=rank)
                # Replace in parent module
                parent_name = '.'.join(name.split('.')[:-1])
                attr_name = name.split('.')[-1]
                parent = model.get_submodule(parent_name)
                setattr(parent, attr_name, lora_layer)

    return model


print("\n" + "=" * 60)
print("LoRA Parameter Comparison")
print("=" * 60)

# Calculate parameter savings
d_model = 4096
num_layers = 32
rank = 8

# Original params in Q, V projections
original_params = 2 * num_layers * d_model * d_model
print(f"Original Q,V params: {original_params:,}")

# LoRA params
lora_params = 2 * num_layers * (d_model * rank + rank * d_model)
print(f"LoRA params (rank={rank}): {lora_params:,}")
print(f"Reduction: {original_params / lora_params:.1f}x ({lora_params/original_params*100:.2f}%)")
```

---

## 6.7 RLHF: Making Models Helpful 🤝

```python
print("=" * 60)
print("RLHF: Reinforcement Learning from Human Feedback")
print("=" * 60)
print("""
The 3-Step RLHF Process:

┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│  STEP 1: SUPERVISED FINE-TUNING (SFT)                               │
│  ────────────────────────────────────                               │
│  • Start with pre-trained model                                      │
│  • Fine-tune on demonstration data                                   │
│  • Human-written examples of ideal responses                         │
│                                                                      │
│              ↓                                                       │
│                                                                      │
│  STEP 2: REWARD MODEL TRAINING                                      │
│  ───────────────────────────────                                    │
│  • Collect comparison data                                           │
│  • Human ranks multiple outputs: A > B > C > D                       │
│  • Train model to predict human preferences                          │
│                                                                      │
│              ↓                                                       │
│                                                                      │
│  STEP 3: PPO OPTIMIZATION                                           │
│  ────────────────────────                                           │
│  • Use reward model as signal                                        │
│  • Optimize policy (LLM) with PPO                                    │
│  • KL penalty to stay close to SFT model                             │
│                                                                      │
│  Objective: maximize R(y|x) - β * KL(π_RL || π_SFT)                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
""")
```

### Reward Model Training

```python
class RewardModel(nn.Module):
    """
    Reward model that predicts human preference scores.
    """

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.reward_head = nn.Linear(base_model.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None):
        # Get last hidden state
        outputs = self.base_model(input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state[:, -1, :]  # Use last token

        # Predict reward
        reward = self.reward_head(last_hidden)
        return reward


def compute_preference_loss(reward_chosen, reward_rejected):
    """
    Bradley-Terry loss for preference learning.

    We want: P(chosen > rejected) = σ(reward_chosen - reward_rejected)
    """
    return -torch.log(torch.sigmoid(reward_chosen - reward_rejected)).mean()


print("\n" + "=" * 60)
print("Reward Model Training Example")
print("=" * 60)
print("""
Training Data Format:

{
    "prompt": "Explain quantum computing",
    "chosen": "Quantum computing uses qubits...[detailed explanation]",
    "rejected": "Quantum computing is computers...[vague response]"
}

The reward model learns to give higher scores to "chosen" responses.
""")
```

---

## 6.8 Key Takeaways 📝

```
┌─────────────────────────────────────────────────────────────────────┐
│                    LLM TRAINING SUMMARY                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  TRAINING OBJECTIVE                                                  │
│  ──────────────────                                                  │
│  • GPT-style: Predict next token (causal LM)                        │
│  • BERT-style: Predict masked tokens (MLM)                          │
│  • Loss: Cross-entropy over vocabulary                               │
│                                                                      │
│  KEY TRAINING TECHNIQUES                                            │
│  ───────────────────────                                            │
│  • AdamW optimizer with weight decay                                 │
│  • Learning rate warmup + cosine decay                               │
│  • Gradient clipping (max norm = 1.0)                               │
│  • Gradient accumulation for large batches                           │
│                                                                      │
│  SCALING LAWS                                                        │
│  ────────────                                                        │
│  • Loss scales predictably with size and data                        │
│  • Compute-optimal: tokens ≈ 20 × parameters                        │
│  • Bigger models + more data = better performance                    │
│                                                                      │
│  FINE-TUNING METHODS                                                │
│  ──────────────────                                                  │
│  • Full fine-tuning: Best but expensive                              │
│  • LoRA: ~0.1% params, similar performance                          │
│  • RLHF: Aligns with human preferences                               │
│                                                                      │
│  COMPUTE REQUIREMENTS                                                │
│  ────────────────────                                                │
│  • FLOPs ≈ 6 × N × D                                                │
│  • Large models need thousands of GPUs                               │
│  • Training costs: $100K - $100M+                                   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔜 Next Up

In [Part 7: Real-World Project](../07-real-world-project/README.md), we'll build a complete Mini-GPT from scratch!

---

[← Previous: Tokenization](../05-tokenization-embeddings/README.md) | [Back to Main](../README.md) | [Next: Real-World Project →](../07-real-world-project/README.md)
