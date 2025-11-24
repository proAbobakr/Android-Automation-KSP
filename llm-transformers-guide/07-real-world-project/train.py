#!/usr/bin/env python3
"""
Training Script for Mini-GPT.

Usage:
    python train.py --data data/sample.txt --epochs 10
    python train.py --data data/shakespeare.txt --epochs 20 --batch_size 64
"""

import argparse
import os
import sys
import math
import time
from typing import Optional
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import GPT
from config import GPTConfig
from dataset import CharDataset, create_dataloader


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Learning rate schedule with warmup and cosine decay."""
    # Warmup
    if step < warmup_steps:
        return max_lr * step / warmup_steps

    # Cosine decay
    if step > max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def train(
    model: GPT,
    train_loader: DataLoader,
    config: GPTConfig,
    device: str = 'cuda',
    eval_interval: int = 100,
    save_path: Optional[str] = None,
) -> None:
    """
    Main training loop.

    Args:
        model: GPT model
        train_loader: Training data loader
        config: Training configuration
        device: Device to train on
        eval_interval: Steps between evaluation
        save_path: Path to save model checkpoints
    """
    model.to(device)
    model.train()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )

    # Calculate total steps
    steps_per_epoch = len(train_loader)
    total_steps = config.max_epochs * steps_per_epoch

    print(f"\n{'='*60}")
    print(f"Training Configuration")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {config.max_epochs}")
    print(f"Batch size: {config.batch_size}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"{'='*60}\n")

    # Mixed precision context
    ctx = torch.amp.autocast(device_type='cuda', dtype=torch.float16) if device == 'cuda' else nullcontext()
    scaler = torch.amp.GradScaler() if device == 'cuda' else None

    # Training loop
    global_step = 0
    best_loss = float('inf')
    start_time = time.time()

    for epoch in range(config.max_epochs):
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # Update learning rate
            lr = get_lr(
                global_step,
                config.warmup_steps,
                total_steps,
                config.learning_rate,
                config.min_lr,
            )
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # Forward pass with mixed precision
            with ctx:
                logits, loss = model(x, y)

            # Backward pass
            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            epoch_loss += loss.item()
            global_step += 1

            # Logging
            if global_step % eval_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                elapsed = time.time() - start_time
                print(f"Step {global_step:6d} | Loss: {loss.item():.4f} | "
                      f"Avg: {avg_loss:.4f} | LR: {lr:.2e} | Time: {elapsed:.1f}s")

        # End of epoch
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = epoch_loss / len(train_loader)
        perplexity = math.exp(avg_epoch_loss)

        print(f"\n{'─'*60}")
        print(f"Epoch {epoch + 1}/{config.max_epochs} Complete")
        print(f"  Average Loss: {avg_epoch_loss:.4f}")
        print(f"  Perplexity: {perplexity:.2f}")
        print(f"  Time: {epoch_time:.1f}s")
        print(f"{'─'*60}\n")

        # Save best model
        if save_path and avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'config': config,
            }, save_path)
            print(f"  ✓ Saved checkpoint to {save_path}")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best loss: {best_loss:.4f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Train Mini-GPT')
    parser.add_argument('--data', type=str, required=True, help='Path to training data')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--block_size', type=int, default=256, help='Context length')
    parser.add_argument('--n_layer', type=int, default=6, help='Number of layers')
    parser.add_argument('--n_head', type=int, default=6, help='Number of attention heads')
    parser.add_argument('--n_embd', type=int, default=384, help='Embedding dimension')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    parser.add_argument('--save', type=str, default='model.pt', help='Path to save model')
    args = parser.parse_args()

    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print(f"Using device: {device}")

    # Load data
    print(f"\nLoading data from {args.data}...")
    with open(args.data, 'r', encoding='utf-8') as f:
        text = f.read()
    print(f"Loaded {len(text):,} characters")

    # Create dataset
    dataset = CharDataset(text, block_size=args.block_size)

    # Create config
    config = GPTConfig(
        vocab_size=dataset.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_epochs=args.epochs,
    )

    # Create model
    model = GPT(config)

    # Create dataloader
    train_loader = create_dataloader(dataset, batch_size=args.batch_size)

    # Train
    train(model, train_loader, config, device=device, save_path=args.save)

    # Save final model and dataset info
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'char_to_idx': dataset.char_to_idx,
        'idx_to_char': dataset.idx_to_char,
    }, args.save)
    print(f"\nFinal model saved to {args.save}")


if __name__ == '__main__':
    main()
