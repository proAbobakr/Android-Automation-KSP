"""
Configuration for Mini-GPT Model.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class GPTConfig:
    """
    Configuration class for Mini-GPT model.

    Contains all hyperparameters for model architecture, training, and generation.
    """

    # Model architecture
    vocab_size: int = 50257          # Size of vocabulary
    block_size: int = 256            # Maximum sequence length (context window)
    n_layer: int = 6                 # Number of transformer blocks
    n_head: int = 6                  # Number of attention heads
    n_embd: int = 384                # Embedding dimension

    # Regularization
    dropout: float = 0.1             # Dropout probability
    bias: bool = True                # Use bias in Linear layers

    # Training hyperparameters
    batch_size: int = 32             # Training batch size
    learning_rate: float = 3e-4      # Peak learning rate
    weight_decay: float = 0.1        # L2 regularization
    betas: tuple = (0.9, 0.95)       # Adam optimizer betas
    max_epochs: int = 10             # Number of training epochs
    warmup_steps: int = 100          # Learning rate warmup steps
    min_lr: float = 1e-5             # Minimum learning rate

    # Generation parameters
    temperature: float = 0.8         # Sampling temperature
    top_k: int = 40                  # Top-k sampling
    top_p: float = 0.9               # Nucleus sampling threshold

    # System
    device: str = 'cuda'             # Device to use ('cuda' or 'cpu')
    seed: int = 42                   # Random seed

    @property
    def d_ff(self) -> int:
        """Feed-forward hidden dimension (typically 4x embedding dim)."""
        return 4 * self.n_embd

    @property
    def d_head(self) -> int:
        """Dimension per attention head."""
        return self.n_embd // self.n_head

    def __post_init__(self):
        """Validate configuration."""
        assert self.n_embd % self.n_head == 0, \
            f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        assert self.dropout >= 0 and self.dropout < 1, \
            f"dropout must be in [0, 1), got {self.dropout}"
        assert self.temperature > 0, \
            f"temperature must be positive, got {self.temperature}"


# Predefined configurations
TINY_CONFIG = GPTConfig(
    vocab_size=1000,
    block_size=64,
    n_layer=2,
    n_head=2,
    n_embd=64,
)

SMALL_CONFIG = GPTConfig(
    vocab_size=10000,
    block_size=128,
    n_layer=4,
    n_head=4,
    n_embd=128,
)

MEDIUM_CONFIG = GPTConfig(
    vocab_size=50257,
    block_size=256,
    n_layer=6,
    n_head=6,
    n_embd=384,
)

LARGE_CONFIG = GPTConfig(
    vocab_size=50257,
    block_size=512,
    n_layer=12,
    n_head=12,
    n_embd=768,
)


def get_config(size: str = 'medium') -> GPTConfig:
    """Get a predefined configuration by size name."""
    configs = {
        'tiny': TINY_CONFIG,
        'small': SMALL_CONFIG,
        'medium': MEDIUM_CONFIG,
        'large': LARGE_CONFIG,
    }
    if size not in configs:
        raise ValueError(f"Unknown config size: {size}. Choose from {list(configs.keys())}")
    return configs[size]
