#!/usr/bin/env python3
"""
Text Generation Script for Mini-GPT.

Usage:
    python generate.py --model model.pt --prompt "Hello" --max_tokens 100
    python generate.py --model model.pt --prompt "To be or not to be" --temperature 0.8
"""

import argparse
import os
import sys

import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import GPT
from config import GPTConfig


def load_model(path: str, device: str = 'cpu'):
    """
    Load trained model from checkpoint.

    Args:
        path: Path to checkpoint file
        device: Device to load model on

    Returns:
        model: Loaded GPT model
        char_to_idx: Character to index mapping
        idx_to_char: Index to character mapping
    """
    print(f"Loading model from {path}...")
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Extract config
    if isinstance(checkpoint['config'], dict):
        config = GPTConfig(**checkpoint['config'])
    else:
        config = checkpoint['config']

    # Create and load model
    model = GPT(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Get vocabulary mappings
    char_to_idx = checkpoint.get('char_to_idx', {})
    idx_to_char = checkpoint.get('idx_to_char', {})

    print(f"Model loaded successfully!")
    print(f"  Vocabulary size: {len(char_to_idx)}")
    print(f"  Block size: {config.block_size}")
    print(f"  Parameters: {model.get_num_params()/1e6:.2f}M")

    return model, char_to_idx, idx_to_char


def encode(text: str, char_to_idx: dict) -> torch.Tensor:
    """Encode text to tensor."""
    return torch.tensor([char_to_idx.get(c, 0) for c in text], dtype=torch.long)


def decode(ids: torch.Tensor, idx_to_char: dict) -> str:
    """Decode tensor to text."""
    return ''.join(idx_to_char.get(i.item(), '?') for i in ids)


@torch.no_grad()
def generate(
    model: GPT,
    prompt: str,
    char_to_idx: dict,
    idx_to_char: dict,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = None,
    top_p: float = None,
    device: str = 'cpu',
) -> str:
    """
    Generate text from a prompt.

    Args:
        model: Trained GPT model
        prompt: Starting text
        char_to_idx: Character to index mapping
        idx_to_char: Index to character mapping
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        top_p: Nucleus sampling
        device: Device to run on

    Returns:
        Generated text string
    """
    model.eval()

    # Encode prompt
    idx = encode(prompt, char_to_idx).unsqueeze(0).to(device)

    # Generate
    generated = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    # Decode
    text = decode(generated[0], idx_to_char)

    return text


def interactive_mode(model, char_to_idx, idx_to_char, device, args):
    """Run interactive generation loop."""
    print("\n" + "="*60)
    print("Interactive Mode")
    print("="*60)
    print("Enter a prompt and press Enter to generate text.")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'config' to see/change generation settings.")
    print("="*60 + "\n")

    temperature = args.temperature
    max_tokens = args.max_tokens
    top_k = args.top_k
    top_p = args.top_p

    while True:
        try:
            prompt = input("\n📝 Prompt: ").strip()

            if prompt.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if prompt.lower() == 'config':
                print(f"\nCurrent settings:")
                print(f"  Temperature: {temperature}")
                print(f"  Max tokens: {max_tokens}")
                print(f"  Top-k: {top_k}")
                print(f"  Top-p: {top_p}")

                # Allow changing settings
                new_temp = input("  New temperature (Enter to keep): ").strip()
                if new_temp:
                    temperature = float(new_temp)

                new_max = input("  New max tokens (Enter to keep): ").strip()
                if new_max:
                    max_tokens = int(new_max)

                continue

            if not prompt:
                continue

            print("\n🤖 Generating...")

            # Generate
            output = generate(
                model,
                prompt,
                char_to_idx,
                idx_to_char,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
            )

            print("\n" + "─"*60)
            print(output)
            print("─"*60)

        except KeyboardInterrupt:
            print("\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description='Generate text with Mini-GPT')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default=None, help='Text prompt')
    parser.add_argument('--max_tokens', type=int, default=100, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=None, help='Top-k sampling')
    parser.add_argument('--top_p', type=float, default=None, help='Nucleus sampling threshold')
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    args = parser.parse_args()

    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print(f"Using device: {device}")

    # Load model
    model, char_to_idx, idx_to_char = load_model(args.model, device)

    # Interactive mode
    if args.interactive or args.prompt is None:
        interactive_mode(model, char_to_idx, idx_to_char, device, args)
    else:
        # Single generation
        print(f"\nPrompt: {args.prompt}")
        print(f"Generating {args.max_tokens} tokens...")
        print(f"Temperature: {args.temperature}")

        output = generate(
            model,
            args.prompt,
            char_to_idx,
            idx_to_char,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
        )

        print("\n" + "="*60)
        print("Generated Text:")
        print("="*60)
        print(output)
        print("="*60)


if __name__ == '__main__':
    main()
