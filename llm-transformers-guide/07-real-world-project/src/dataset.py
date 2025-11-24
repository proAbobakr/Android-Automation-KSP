"""
Dataset Classes for Language Modeling.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional
import os


class TextDataset(Dataset):
    """
    Dataset for causal language modeling.

    Takes text and creates training examples where:
    - Input: tokens[:-1]
    - Target: tokens[1:]
    """

    def __init__(
        self,
        texts: List[str],
        tokenizer,
        block_size: int = 256,
        stride: Optional[int] = None,
    ):
        """
        Args:
            texts: List of text strings
            tokenizer: Tokenizer instance with encode/decode methods
            block_size: Maximum sequence length
            stride: Step size for sliding window (default: block_size)
        """
        self.block_size = block_size
        self.stride = stride or block_size
        self.examples = []

        # Tokenize all texts
        all_tokens = []
        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            all_tokens.extend(tokens)

        # Create examples with sliding window
        for i in range(0, len(all_tokens) - block_size, self.stride):
            chunk = all_tokens[i:i + block_size + 1]  # +1 for target
            if len(chunk) == block_size + 1:
                self.examples.append(chunk)

        print(f"Created {len(self.examples)} training examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        chunk = self.examples[idx]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


class CharDataset(Dataset):
    """
    Character-level dataset for language modeling.

    Simpler than BPE, good for small experiments.
    """

    def __init__(self, text: str, block_size: int = 256):
        """
        Args:
            text: Raw text string
            block_size: Maximum sequence length
        """
        self.block_size = block_size

        # Build vocabulary
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}

        # Encode entire text
        self.data = torch.tensor([self.char_to_idx[c] for c in text], dtype=torch.long)

        print(f"Dataset: {len(self.data)} characters, {self.vocab_size} unique")

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

    def encode(self, text: str) -> torch.Tensor:
        """Encode text to tensor."""
        return torch.tensor([self.char_to_idx.get(c, 0) for c in text], dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        """Decode tensor to text."""
        return ''.join(self.idx_to_char.get(i.item(), '?') for i in ids)


def load_text_file(path: str) -> str:
    """Load text from a file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"Loaded {len(text):,} characters from {path}")
    return text


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for training."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


if __name__ == "__main__":
    # Test the dataset
    print("Testing CharDataset")
    print("=" * 50)

    # Sample text
    text = """
    The quick brown fox jumps over the lazy dog.
    Pack my box with five dozen liquor jugs.
    How vexingly quick daft zebras jump!
    The five boxing wizards jump quickly.
    """ * 100

    # Create dataset
    dataset = CharDataset(text, block_size=64)

    # Get a sample
    x, y = dataset[0]
    print(f"\nSample input shape: {x.shape}")
    print(f"Sample target shape: {y.shape}")

    # Decode sample
    print(f"\nInput text: '{dataset.decode(x)}'")
    print(f"Target text: '{dataset.decode(y)}'")

    # Create dataloader
    loader = create_dataloader(dataset, batch_size=8)
    batch_x, batch_y = next(iter(loader))
    print(f"\nBatch input shape: {batch_x.shape}")
    print(f"Batch target shape: {batch_y.shape}")

    print("\n✓ Dataset tests passed!")
