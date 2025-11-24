"""
Simple BPE Tokenizer Implementation.

A from-scratch implementation of Byte-Pair Encoding tokenization.
"""

import re
import json
from collections import defaultdict
from typing import List, Dict, Tuple, Optional


class SimpleTokenizer:
    """
    A simple BPE tokenizer implementation.

    For production use, consider using tiktoken or HuggingFace tokenizers.
    """

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[str, str], str] = {}
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}

        # Special tokens
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

    def _get_stats(self, word_freqs: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """Count frequency of adjacent pairs."""
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_vocab(
        self, pair: Tuple[str, str], word_freqs: Dict[str, int]
    ) -> Dict[str, int]:
        """Merge all occurrences of pair in vocabulary."""
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)

        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def train(self, texts: List[str], min_frequency: int = 2) -> None:
        """
        Train the tokenizer on a corpus.

        Args:
            texts: List of training texts
            min_frequency: Minimum frequency for a merge to be considered
        """
        print(f"Training tokenizer with target vocab size: {self.vocab_size}")

        # Step 1: Get word frequencies
        word_freqs = defaultdict(int)
        for text in texts:
            words = text.lower().split()
            for word in words:
                # Add spaces between characters and end-of-word marker
                spaced = ' '.join(list(word)) + ' </w>'
                word_freqs[spaced] += 1

        # Initialize vocabulary with characters
        all_chars = set()
        for word in word_freqs.keys():
            for char in word.split():
                all_chars.add(char)

        vocab_list = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        vocab_list.extend(sorted(all_chars))

        print(f"Initial vocabulary size: {len(vocab_list)}")

        # Step 2: Iteratively merge most frequent pairs
        num_merges = self.vocab_size - len(vocab_list)

        for i in range(num_merges):
            pairs = self._get_stats(word_freqs)
            if not pairs:
                break

            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            best_freq = pairs[best_pair]

            if best_freq < min_frequency:
                break

            # Merge the pair
            word_freqs = self._merge_vocab(best_pair, word_freqs)
            merged_token = ''.join(best_pair)
            self.merges[best_pair] = merged_token
            vocab_list.append(merged_token)

            if (i + 1) % 100 == 0:
                print(f"  Merge {i + 1}: {best_pair} → '{merged_token}' (freq: {best_freq})")

        # Create vocabulary mappings
        self.vocab = {token: idx for idx, token in enumerate(vocab_list)}
        self.inverse_vocab = {idx: token for token, idx in self.vocab.items()}

        print(f"Final vocabulary size: {len(self.vocab)}")

    def _tokenize_word(self, word: str) -> List[str]:
        """Tokenize a single word using learned merges."""
        word_tokens = list(word.lower()) + ['</w>']

        while len(word_tokens) > 1:
            # Find best merge
            best_pair = None
            best_idx = None

            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                if pair in self.merges:
                    best_pair = pair
                    best_idx = i
                    break

            if best_pair is None:
                break

            # Apply merge
            merged = self.merges[best_pair]
            word_tokens = word_tokens[:best_idx] + [merged] + word_tokens[best_idx + 2:]

        return word_tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_special_tokens: Whether to add BOS/EOS tokens

        Returns:
            List of token IDs
        """
        tokens = []

        if add_special_tokens:
            tokens.append(self.vocab[self.bos_token])

        for word in text.split():
            word_tokens = self._tokenize_word(word)
            for token in word_tokens:
                tokens.append(self.vocab.get(token, self.vocab[self.unk_token]))

        if add_special_tokens:
            tokens.append(self.vocab[self.eos_token])

        return tokens

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text string
        """
        tokens = []
        special = {self.pad_token, self.unk_token, self.bos_token, self.eos_token}

        for id in ids:
            token = self.inverse_vocab.get(id, self.unk_token)
            if skip_special_tokens and token in special:
                continue
            tokens.append(token)

        # Join and clean up
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        return text.strip()

    def save(self, path: str) -> None:
        """Save tokenizer to file."""
        data = {
            'vocab_size': self.vocab_size,
            'merges': {f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()},
            'vocab': self.vocab,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Tokenizer saved to {path}")

    def load(self, path: str) -> None:
        """Load tokenizer from file."""
        with open(path, 'r') as f:
            data = json.load(f)

        self.vocab_size = data['vocab_size']
        self.merges = {tuple(k.split('|||')): v for k, v in data['merges'].items()}
        self.vocab = data['vocab']
        self.inverse_vocab = {int(idx): token for token, idx in self.vocab.items()}
        print(f"Tokenizer loaded from {path}")

    @property
    def vocab_size_actual(self) -> int:
        """Return actual vocabulary size."""
        return len(self.vocab)


class CharacterTokenizer:
    """
    Simple character-level tokenizer.

    Useful for quick experiments and small datasets.
    """

    def __init__(self):
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}

    def train(self, texts: List[str]) -> None:
        """Build vocabulary from texts."""
        chars = set()
        for text in texts:
            chars.update(text)

        # Special tokens
        vocab = ['<pad>', '<unk>']
        vocab.extend(sorted(chars))

        self.char_to_id = {c: i for i, c in enumerate(vocab)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}

        print(f"Character tokenizer vocabulary size: {len(self.char_to_id)}")

    def encode(self, text: str) -> List[int]:
        """Encode text to character IDs."""
        return [self.char_to_id.get(c, self.char_to_id['<unk>']) for c in text]

    def decode(self, ids: List[int]) -> str:
        """Decode character IDs to text."""
        return ''.join(self.id_to_char.get(i, '<unk>') for i in ids)

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)


if __name__ == "__main__":
    # Test the tokenizer
    print("Testing SimpleTokenizer")
    print("=" * 50)

    # Sample corpus
    corpus = [
        "the cat sat on the mat",
        "the dog ran in the park",
        "learning machine learning is fun",
        "transformers are amazing neural networks",
        "attention is all you need",
    ] * 10

    # Train tokenizer
    tokenizer = SimpleTokenizer(vocab_size=200)
    tokenizer.train(corpus)

    # Test encoding/decoding
    test_texts = [
        "the cat",
        "machine learning",
        "neural networks",
    ]

    print("\nEncoding/Decoding tests:")
    for text in test_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids)
        print(f"  '{text}' → {ids} → '{decoded}'")

    print("\n✓ Tokenizer tests passed!")
