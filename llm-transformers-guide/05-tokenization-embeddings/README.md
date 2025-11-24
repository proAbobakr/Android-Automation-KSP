# Part 5: Tokenization and Embeddings

> How text becomes numbers that neural networks can understand.

## 🎯 Learning Goals

- Understand why tokenization is needed
- Learn different tokenization methods
- Master BPE (Byte-Pair Encoding)
- Understand word embeddings
- Learn about embedding layers in transformers

---

## 5.1 The Fundamental Problem 🤔

Neural networks only understand **numbers**, not text!

```
Input: "Hello, how are you?"

Neural Network: "I need numbers! What are these squiggly symbols?!"

Solution: Convert text → numbers → process → numbers → text

"Hello" → [15496] → [Neural Network Magic] → [0.92, 0.03, 0.05] → "Hi"
```

### The Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                     TEXT TO PREDICTION PIPELINE                       │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  "Hello world"                                                        │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐                                                      │
│  │ TOKENIZER   │  Split into subwords: ["Hel", "lo", " world"]       │
│  └─────────────┘                                                      │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐                                                      │
│  │  VOCAB      │  Convert to IDs: [1534, 287, 995]                   │
│  │  LOOKUP     │                                                      │
│  └─────────────┘                                                      │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐                                                      │
│  │ EMBEDDING   │  IDs → Dense vectors: [[0.1, -0.3, ...], ...]       │
│  │   LAYER     │  Shape: (3, 768)                                    │
│  └─────────────┘                                                      │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐                                                      │
│  │ TRANSFORMER │  Process with attention                              │
│  │   LAYERS    │                                                      │
│  └─────────────┘                                                      │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐                                                      │
│  │   OUTPUT    │  Logits over vocabulary                              │
│  │    HEAD     │  Shape: (3, vocab_size)                             │
│  └─────────────┘                                                      │
│       │                                                               │
│       ▼                                                               │
│  Prediction: "!" (most likely next token)                            │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 5.2 Tokenization Methods Evolution 📈

### Method 1: Character-Level

```python
def char_tokenize(text):
    """Split text into individual characters."""
    return list(text)

text = "Hello world!"
tokens = char_tokenize(text)
print(f"Text: '{text}'")
print(f"Tokens: {tokens}")
print(f"Token count: {len(tokens)}")
```

**Output:**
```
Text: 'Hello world!'
Tokens: ['H', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd', '!']
Token count: 12
```

**Pros & Cons:**
```
✅ Small vocabulary (~100 characters)
✅ Can handle ANY text (no unknown words)
❌ Very long sequences (expensive attention)
❌ Hard to learn word meanings
```

### Method 2: Word-Level

```python
def word_tokenize(text):
    """Split text into words."""
    import re
    return re.findall(r'\b\w+\b|[^\w\s]', text)

text = "Hello world! How's the weather?"
tokens = word_tokenize(text)
print(f"Text: '{text}'")
print(f"Tokens: {tokens}")
print(f"Token count: {len(tokens)}")
```

**Output:**
```
Text: "Hello world! How's the weather?"
Tokens: ['Hello', 'world', '!', 'How', 's', 'the', 'weather', '?']
Token count: 8
```

**Pros & Cons:**
```
✅ Meaningful units
✅ Shorter sequences
❌ HUGE vocabulary needed (millions of words)
❌ Can't handle new/rare words (OOV problem)
❌ "running", "runs", "ran" are separate tokens
```

### Method 3: Subword Tokenization (The Winner!)

```
Subword methods find the sweet spot:
- Common words stay whole: "the" → ["the"]
- Rare words get split: "transformers" → ["transform", "ers"]
- Unknown words can be assembled: "ChatGPT" → ["Chat", "G", "PT"]

This is what modern LLMs use!
```

---

## 5.3 Byte-Pair Encoding (BPE) 🔤

BPE is the most popular subword tokenization method.

### How BPE Works

```
1. Start with character vocabulary
2. Count all adjacent pairs
3. Merge the most frequent pair
4. Repeat until vocabulary size reached

Example Training:

Corpus: "low low low low low lower lower newest newest newest widest"

Step 0 (Initial):
  Vocabulary: [l, o, w, e, r, n, s, t, i, d, ' ']
  Words: ['l o w', 'l o w e r', 'n e w e s t', 'w i d e s t']

Step 1:
  Most frequent pair: ('l', 'o') appears 7 times
  Merge → 'lo'
  Words: ['lo w', 'lo w e r', 'n e w e s t', 'w i d e s t']

Step 2:
  Most frequent pair: ('lo', 'w') appears 7 times
  Merge → 'low'
  Words: ['low', 'low e r', 'n e w e s t', 'w i d e s t']

Step 3:
  Most frequent pair: ('e', 's') appears 4 times
  Merge → 'es'
  Words: ['low', 'low e r', 'n e w es t', 'w i d es t']

... continue until desired vocabulary size
```

### BPE Implementation

```python
from collections import defaultdict
import re

class SimpleBPE:
    """
    Simple Byte-Pair Encoding implementation.
    """

    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.merges = {}  # (pair) → merged token
        self.vocab = {}   # token → id

    def _get_stats(self, word_freqs):
        """Count frequency of adjacent pairs."""
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_vocab(self, pair, word_freqs):
        """Merge all occurrences of pair in vocabulary."""
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)

        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def train(self, corpus):
        """
        Train BPE on a corpus.

        Args:
            corpus: List of strings (documents/sentences)
        """
        # Step 1: Get word frequencies
        word_freqs = defaultdict(int)
        for text in corpus:
            words = text.lower().split()
            for word in words:
                # Add space-separated characters
                spaced = ' '.join(list(word)) + ' </w>'  # </w> marks word end
                word_freqs[spaced] += 1

        # Initialize vocabulary with characters
        all_chars = set()
        for word in word_freqs.keys():
            for char in word.split():
                all_chars.add(char)

        vocab = list(all_chars)

        print(f"Initial vocabulary size: {len(vocab)}")
        print(f"Target vocabulary size: {self.vocab_size}")
        print(f"Training...")

        # Step 2: Iteratively merge most frequent pairs
        num_merges = self.vocab_size - len(vocab)

        for i in range(num_merges):
            pairs = self._get_stats(word_freqs)
            if not pairs:
                break

            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            best_freq = pairs[best_pair]

            if best_freq < 2:  # Stop if no frequent pairs
                break

            # Merge the pair
            word_freqs = self._merge_vocab(best_pair, word_freqs)
            merged_token = ''.join(best_pair)
            self.merges[best_pair] = merged_token
            vocab.append(merged_token)

            if (i + 1) % 100 == 0:
                print(f"  Merge {i + 1}: {best_pair} → '{merged_token}' (freq: {best_freq})")

        # Create vocabulary mapping
        self.vocab = {token: idx for idx, token in enumerate(vocab)}
        print(f"\nFinal vocabulary size: {len(self.vocab)}")

    def tokenize(self, text):
        """
        Tokenize text using learned merges.

        Args:
            text: String to tokenize

        Returns:
            List of tokens
        """
        words = text.lower().split()
        tokens = []

        for word in words:
            # Start with characters
            word_tokens = list(word) + ['</w>']

            # Apply merges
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

            tokens.extend(word_tokens)

        return tokens

    def encode(self, text):
        """Convert text to token IDs."""
        tokens = self.tokenize(text)
        return [self.vocab.get(t, self.vocab.get('<unk>', 0)) for t in tokens]

    def decode(self, ids):
        """Convert token IDs back to text."""
        id_to_token = {v: k for k, v in self.vocab.items()}
        tokens = [id_to_token.get(i, '<unk>') for i in ids]
        text = ''.join(tokens).replace('</w>', ' ').strip()
        return text


# Train BPE
print("=" * 60)
print("Training BPE Tokenizer")
print("=" * 60)

corpus = [
    "the cat sat on the mat",
    "the dog ran in the park",
    "learning machine learning is interesting",
    "transformers transform natural language processing",
    "attention is all you need for neural networks",
    "the quick brown fox jumps over the lazy dog",
] * 10  # Repeat for more training data

bpe = SimpleBPE(vocab_size=100)
bpe.train(corpus)

# Test tokenization
print("\n" + "=" * 60)
print("Testing BPE Tokenization")
print("=" * 60)

test_texts = [
    "the cat",
    "transformer",
    "machine learning",
    "attention mechanism"
]

for text in test_texts:
    tokens = bpe.tokenize(text)
    ids = bpe.encode(text)
    print(f"\nText: '{text}'")
    print(f"Tokens: {tokens}")
    print(f"IDs: {ids}")
```

---

## 5.4 Modern Tokenizers 🚀

### GPT-2 / GPT-3 / GPT-4: BPE with Byte-level Fallback

```python
# Using the tiktoken library (OpenAI's tokenizer)

# pip install tiktoken

import tiktoken

# Get encoder for different models
enc = tiktoken.get_encoding("cl100k_base")  # GPT-4

text = "Hello, world! This is a test of tokenization."

# Encode
tokens = enc.encode(text)
print(f"Text: '{text}'")
print(f"Token IDs: {tokens}")
print(f"Token count: {len(tokens)}")

# Decode individual tokens
print("\nTokens decoded:")
for token_id in tokens:
    token = enc.decode([token_id])
    print(f"  {token_id:5d} → '{token}'")

# Special tokens
print(f"\nVocabulary size: {enc.n_vocab:,}")
```

**Example Output:**
```
Text: 'Hello, world! This is a test of tokenization.'
Token IDs: [9906, 11, 1917, 0, 1115, 374, 264, 1296, 315, 4037, 2065, 13]
Token count: 12

Tokens decoded:
  9906 → 'Hello'
 11 → ','
  1917 → ' world'
     0 → '!'
  1115 → ' This'
   374 → ' is'
   264 → ' a'
  1296 → ' test'
   315 → ' of'
  4037 → ' token'
  2065 → 'ization'
    13 → '.'

Vocabulary size: 100,277
```

### BERT / RoBERTa: WordPiece

```python
# Using HuggingFace transformers

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Transformers are revolutionizing NLP!"

# Tokenize
tokens = tokenizer.tokenize(text)
ids = tokenizer.encode(text)

print(f"Text: '{text}'")
print(f"Tokens: {tokens}")
print(f"IDs: {ids}")

# Notice the ## prefix for subword continuations
# "revolutionizing" → ["revolution", "##izing"]
```

**Example Output:**
```
Text: 'Transformers are revolutionizing NLP!'
Tokens: ['transformers', 'are', 'revolution', '##izing', 'nl', '##p', '!']
IDs: [101, 19081, 2024, 4329, 6026, 17953, 2361, 999, 102]
```

### LLaMA / Modern Models: SentencePiece BPE

```python
# SentencePiece (used by LLaMA, T5, etc.)

import sentencepiece as spm

# Train a SentencePiece model
# spm.SentencePieceTrainer.train(
#     input='corpus.txt',
#     model_prefix='tokenizer',
#     vocab_size=32000,
#     model_type='bpe'
# )

# Load and use
# sp = spm.SentencePieceProcessor(model_file='tokenizer.model')
# tokens = sp.encode('Hello world', out_type=str)
```

---

## 5.5 Tokenization Comparison 📊

```
Tokenizing: "ChatGPT is revolutionizing artificial intelligence!"

┌──────────────┬─────────────────────────────────────────────────────┬───────┐
│ Model        │ Tokens                                              │ Count │
├──────────────┼─────────────────────────────────────────────────────┼───────┤
│ Character    │ [C,h,a,t,G,P,T, ,i,s, ,r,e,v,o,l,u,t,i,o,n,...]    │ 53    │
│ Word         │ [ChatGPT, is, revolutionizing, artificial, ...]     │ 5     │
│ GPT-2 (BPE)  │ [Chat, G, PT, Ġis, Ġrevolution, izing, Ġartificial]│ 9     │
│ GPT-4 (BPE)  │ [Chat, GPT, Ġis, Ġrevolutionizing, Ġartificial]    │ 7     │
│ BERT (WP)    │ [chat, ##g, ##pt, is, revolution, ##izing, ...]    │ 10    │
└──────────────┴─────────────────────────────────────────────────────┴───────┘

Ġ = space before token (GPT style)
## = continuation of previous token (BERT style)
```

---

## 5.6 Word Embeddings: From Tokens to Vectors 📐

### What are Embeddings?

```
Embeddings represent words as dense vectors where:
- Similar words have similar vectors
- Relationships are preserved geometrically

Example (simplified 3D):
    king  = [0.8, 0.2, 0.9]
    queen = [0.7, 0.3, 0.9]
    man   = [0.9, 0.1, 0.1]
    woman = [0.8, 0.2, 0.1]

Famous relationship:
    king - man + woman ≈ queen
    [0.8, 0.2, 0.9] - [0.9, 0.1, 0.1] + [0.8, 0.2, 0.1] = [0.7, 0.3, 0.9]
```

### Embedding Layer Implementation

```python
import numpy as np

class EmbeddingLayer:
    """
    Embedding layer that converts token IDs to dense vectors.

    This is essentially a learned lookup table.
    """

    def __init__(self, vocab_size, embedding_dim):
        """
        Args:
            vocab_size: Number of unique tokens
            embedding_dim: Dimension of embedding vectors
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Initialize embeddings (normally learned during training)
        # Using Xavier initialization
        scale = np.sqrt(2.0 / (vocab_size + embedding_dim))
        self.embeddings = np.random.randn(vocab_size, embedding_dim) * scale

    def forward(self, token_ids):
        """
        Look up embeddings for given token IDs.

        Args:
            token_ids: Array of shape (batch_size, sequence_length)

        Returns:
            Embeddings of shape (batch_size, sequence_length, embedding_dim)
        """
        return self.embeddings[token_ids]

    def similarity(self, token_id1, token_id2):
        """Compute cosine similarity between two tokens."""
        vec1 = self.embeddings[token_id1]
        vec2 = self.embeddings[token_id2]
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


# Example
print("=" * 60)
print("Embedding Layer Demo")
print("=" * 60)

vocab_size = 10000
embedding_dim = 256

embedding_layer = EmbeddingLayer(vocab_size, embedding_dim)

# Simulate tokenized input: batch of 2 sequences, each 5 tokens
token_ids = np.array([
    [42, 156, 287, 998, 5],    # "Hello how are you ?"
    [17, 88, 456, 12, 999]     # "I am fine thanks !"
])

embeddings = embedding_layer.forward(token_ids)

print(f"Token IDs shape: {token_ids.shape}")
print(f"Embeddings shape: {embeddings.shape}")
print(f"\nFirst token (ID 42) embedding (first 10 values):")
print(np.round(embeddings[0, 0, :10], 4))
```

### Pre-trained Word Embeddings

```python
# Using pre-trained embeddings (GloVe, Word2Vec, FastText)

# Example with gensim
# from gensim.models import KeyedVectors
# model = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)

# Simulated example with common word relationships
print("\n" + "=" * 60)
print("Word Embedding Relationships (Conceptual)")
print("=" * 60)

# Simulated embeddings showing relationships
word_vectors = {
    'king':   np.array([0.8, 0.2, 0.9, 0.5]),
    'queen':  np.array([0.7, 0.3, 0.9, 0.5]),
    'man':    np.array([0.9, 0.1, 0.1, 0.5]),
    'woman':  np.array([0.8, 0.2, 0.1, 0.5]),
    'paris':  np.array([0.1, 0.8, 0.3, 0.9]),
    'france': np.array([0.2, 0.9, 0.3, 0.8]),
    'berlin': np.array([0.1, 0.8, 0.3, 0.1]),
    'germany':np.array([0.2, 0.9, 0.3, 0.2]),
}

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def analogy(a, b, c, word_vectors):
    """Find d such that a:b :: c:d (a is to b as c is to ?)"""
    target = word_vectors[b] - word_vectors[a] + word_vectors[c]

    best_word = None
    best_sim = -1

    for word, vec in word_vectors.items():
        if word in [a, b, c]:
            continue
        sim = cosine_similarity(target, vec)
        if sim > best_sim:
            best_sim = sim
            best_word = word

    return best_word, best_sim

# Test analogies
print("\nWord Analogies:")
print("-" * 40)

result, sim = analogy('king', 'queen', 'man', word_vectors)
print(f"king : queen :: man : {result} (similarity: {sim:.3f})")

result, sim = analogy('paris', 'france', 'berlin', word_vectors)
print(f"paris : france :: berlin : {result} (similarity: {sim:.3f})")

# Similarity between related words
print("\nWord Similarities:")
print("-" * 40)
pairs = [('king', 'queen'), ('king', 'man'), ('paris', 'france'), ('paris', 'berlin')]
for w1, w2 in pairs:
    sim = cosine_similarity(word_vectors[w1], word_vectors[w2])
    print(f"similarity({w1}, {w2}) = {sim:.3f}")
```

---

## 5.7 Special Tokens 🏷️

Modern tokenizers use special tokens for various purposes:

```python
print("=" * 60)
print("Special Tokens in Different Models")
print("=" * 60)

special_tokens = {
    "GPT-2/GPT-3": {
        "<|endoftext|>": "End of document",
        "<|padding|>": "Padding token",
    },
    "GPT-4 / ChatGPT": {
        "<|endoftext|>": "End of text",
        "<|im_start|>": "Message start",
        "<|im_end|>": "Message end",
    },
    "BERT": {
        "[CLS]": "Classification token (start)",
        "[SEP]": "Separator between sentences",
        "[MASK]": "Masked token for MLM",
        "[PAD]": "Padding",
        "[UNK]": "Unknown token",
    },
    "LLaMA": {
        "<s>": "Beginning of sequence",
        "</s>": "End of sequence",
        "<unk>": "Unknown token",
    },
    "T5": {
        "<pad>": "Padding",
        "</s>": "End of sequence",
        "<extra_id_0>": "Sentinel tokens for span corruption",
    }
}

for model, tokens in special_tokens.items():
    print(f"\n{model}:")
    for token, description in tokens.items():
        print(f"  {token:20s} → {description}")
```

### Using Special Tokens

```python
# Example: Preparing input for BERT

def prepare_bert_input(sentence1, sentence2=None):
    """
    Prepare input in BERT format.

    Single sentence: [CLS] sentence [SEP]
    Two sentences:   [CLS] sent1 [SEP] sent2 [SEP]
    """
    tokens = ["[CLS]"]

    # Add first sentence
    tokens.extend(sentence1.lower().split())
    tokens.append("[SEP]")

    # Add second sentence if provided
    if sentence2:
        tokens.extend(sentence2.lower().split())
        tokens.append("[SEP]")

    # Create segment IDs (0 for first segment, 1 for second)
    segment_ids = [0] * (len(sentence1.split()) + 2)
    if sentence2:
        segment_ids.extend([1] * (len(sentence2.split()) + 1))

    return tokens, segment_ids

# Example
sent1 = "The cat sat on the mat"
sent2 = "It was a fluffy cat"

tokens, segments = prepare_bert_input(sent1, sent2)

print("\nBERT Input Preparation:")
print("-" * 40)
print(f"Sentence 1: '{sent1}'")
print(f"Sentence 2: '{sent2}'")
print(f"\nTokens: {tokens}")
print(f"Segment IDs: {segments}")
```

---

## 5.8 Tokenization Challenges 🎯

### Challenge 1: Numbers

```python
print("=" * 60)
print("Challenge: Number Tokenization")
print("=" * 60)

# Numbers are often split in unexpected ways
numbers = ["123", "1234", "12345", "1000000", "3.14159"]

# Simulated GPT-style tokenization
def simulate_number_tokenization(num_str):
    # GPT-style: often splits every 1-3 digits
    if '.' in num_str:
        return [num_str]  # Decimals often kept together
    if len(num_str) <= 3:
        return [num_str]
    # Split into chunks
    chunks = []
    for i in range(0, len(num_str), 3):
        chunks.append(num_str[i:i+3])
    return chunks

for num in numbers:
    tokens = simulate_number_tokenization(num)
    print(f"{num:12s} → {tokens}")

print("""
Problem: "1000" and "1000000" have very different tokenizations!
This makes arithmetic harder for LLMs.
""")
```

### Challenge 2: Multilingual Text

```python
print("=" * 60)
print("Challenge: Multilingual Tokenization")
print("=" * 60)

texts = {
    "English": "Hello world",
    "Chinese": "你好世界",
    "Arabic": "مرحبا بالعالم",
    "Japanese": "こんにちは世界",
}

# Different languages have different token efficiency
# Chinese often needs more tokens per concept
print("""
Token efficiency varies by language:

English: "Hello world" → ~2 tokens
Chinese: "你好世界" → ~4-8 tokens (each character often separate)
Arabic:  "مرحبا بالعالم" → ~6-10 tokens

This affects:
- Context window usage
- Cost (tokens = money)
- Processing speed
""")
```

### Challenge 3: Code

```python
print("=" * 60)
print("Challenge: Code Tokenization")
print("=" * 60)

code = '''def hello_world():
    print("Hello, World!")
'''

print("Code tokenization challenges:")
print("-" * 40)
print("""
1. Indentation matters in Python
   - Spaces/tabs tokenized differently
   - "    " might be 1 or 4 tokens

2. Identifiers get split
   - "hello_world" → ["hello", "_", "world"]
   - "getUserData" → ["get", "User", "Data"]

3. Special characters
   - "==" might be 1 or 2 tokens
   - ">>>" varies by tokenizer

4. String contents
   - Strings are tokenized character-by-character
   - Long strings = many tokens
""")
```

---

## 5.9 Key Takeaways 📝

```
Summary: Text → Numbers Pipeline

┌─────────────────────────────────────────────────────────────┐
│                    TOKENIZATION HIERARCHY                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Character:  Smallest unit, huge sequences                   │
│      ↓                                                       │
│  Subword:    Sweet spot! BPE, WordPiece, SentencePiece      │
│      ↓                                                       │
│  Word:       Meaningful but vocabulary explosion             │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│                    EMBEDDING PROPERTIES                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  • Dense vectors (not sparse)                               │
│  • Learned during training                                   │
│  • Capture semantic relationships                            │
│  • Dimension typically 256-4096                             │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│                    MODEL COMPARISON                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  GPT-4:    ~100k vocab, BPE, byte-level fallback           │
│  LLaMA:    ~32k vocab, SentencePiece BPE                    │
│  BERT:     ~30k vocab, WordPiece                            │
│  Claude:   ~100k vocab, BPE-based                           │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔜 Next Up

In [Part 6: Training LLMs](../06-training-llms/README.md), we'll learn how these models actually learn!

---

[← Previous: Code Examples](../04-code-examples/README.md) | [Back to Main](../README.md) | [Next: Training LLMs →](../06-training-llms/README.md)
