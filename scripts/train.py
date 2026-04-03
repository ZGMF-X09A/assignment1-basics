"""
Training script for Transformer Language Model.

Features:
- Configurable model and optimizer hyperparameters
- Memory-efficient data loading with np.memmap
- Checkpoint serialization and resumption
- Periodic training and validation logging
- Cosine learning rate schedule with warmup
- Gradient clipping
- Optional Weights & Biases integration
"""

import os
import sys
import time
import json
import math
import argparse
import pathlib
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.model import TransformerLM


class AdamW(Optimizer):
    """AdamW optimizer with decoupled weight decay."""
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Weight decay (decoupled)
                p.data.mul_(1 - group['lr'] * group['weight_decay'])
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                
                state['step'] += 1
                grad = p.grad.data
                
                # Update biased first moment estimate
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Update biased second raw moment estimate
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Compute denominator
                denom = exp_avg_sq.sqrt().add_(group['eps'])
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1
                
                # Update parameters
                p.data.addcdiv_(exp_avg, denom, value=-step_size)
        
        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int
) -> float:
    """
    Cosine learning rate schedule with linear warmup.
    
    Args:
        it: Current iteration.
        max_learning_rate: Maximum learning rate after warmup.
        min_learning_rate: Minimum learning rate after cosine decay.
        warmup_iters: Number of warmup iterations.
        cosine_cycle_iters: Total iterations for cosine cycle.
    
    Returns:
        Learning rate for current iteration.
    """
    if it < warmup_iters:
        # Linear warmup
        return (it / warmup_iters) * max_learning_rate
    elif it <= cosine_cycle_iters:
        # Cosine annealing
        t = it - warmup_iters
        T = cosine_cycle_iters - warmup_iters
        cos_value = math.cos(math.pi * t / T)
        return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + cos_value)
    else:
        # Maintain minimum learning rate
        return min_learning_rate


def clip_gradients(parameters, max_l2_norm: float) -> float:
    """
    Clip gradients by global L2 norm.
    
    Args:
        parameters: Model parameters.
        max_l2_norm: Maximum L2 norm.
    
    Returns:
        Total gradient norm before clipping.
    """
    params_with_grad = [p for p in parameters if p.grad is not None]
    
    if not params_with_grad:
        return 0.0
    
    # Compute total norm
    total_norm = torch.sqrt(
        sum(torch.sum(p.grad.data ** 2) for p in params_with_grad)
    )
    
    # Clip if needed
    clip_coef = max_l2_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in params_with_grad:
            p.grad.data.mul_(clip_coef)
    
    return total_norm.item()


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample a batch from the dataset.
    
    Args:
        dataset: 1D array of token IDs.
        batch_size: Number of sequences to sample.
        context_length: Length of each sequence.
        device: Device to place tensors on.
    
    Returns:
        Tuple of (input_ids, targets) tensors.
    """
    max_start_idx = len(dataset) - context_length - 1
    start_indices = np.random.randint(0, max_start_idx, size=batch_size)
    
    inputs = torch.zeros((batch_size, context_length), dtype=torch.long)
    targets = torch.zeros((batch_size, context_length), dtype=torch.long)
    
    for i, start_idx in enumerate(start_indices):
        inputs[i] = torch.from_numpy(
            dataset[start_idx : start_idx + context_length].astype(np.int64)
        )
        targets[i] = torch.from_numpy(
            dataset[start_idx + 1 : start_idx + context_length + 1].astype(np.int64)
        )
    
    return inputs.to(device), targets.to(device)


def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute cross-entropy loss.
    
    Args:
        logits: Predicted logits of shape (batch_size, seq_len, vocab_size).
        targets: Target token IDs of shape (batch_size, seq_len).
    
    Returns:
        Scalar loss tensor.
    """
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    loss = nn.functional.cross_entropy(logits_flat, targets_flat)
    return loss


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    num_batches: int = 10
) -> float:
    """
    Estimate loss on a dataset.
    
    Args:
        model: The model to evaluate.
        dataset: Dataset to evaluate on.
        batch_size: Batch size.
        context_length: Context length.
        device: Device.
        num_batches: Number of batches to average over.
    
    Returns:
        Average loss.
    """
    model.eval()
    losses = []
    
    for _ in range(num_batches):
        inputs, targets = get_batch(dataset, batch_size, context_length, device)
        logits = model(inputs)
        loss = compute_loss(logits, targets)
        losses.append(loss.item())
    
    model.train()
    return np.mean(losses)


def save_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    iteration: int,
    config: Dict[str, Any],
    checkpoint_path: str
):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save.
        optimizer: Optimizer to save.
        iteration: Current iteration.
        config: Training configuration.
        checkpoint_path: Path to save checkpoint.
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration,
        'config': config
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None
) -> int:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint.
        model: Model to load state into.
        optimizer: Optional optimizer to load state into.
    
    Returns:
        Iteration number from checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    iteration = checkpoint.get('iteration', 0)
    print(f"Checkpoint loaded from {checkpoint_path} (iteration {iteration})")
    return iteration


def train(args):
    """Main training function."""
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    print(f"Using device: {device}")
    
    # Load data using memmap for memory efficiency
    print("Loading training data...")
    train_data = np.memmap(args.train_data, dtype=np.int32, mode='r')
    print(f"Training data: {len(train_data):,} tokens")
    
    if args.val_data:
        print("Loading validation data...")
        val_data = np.memmap(args.val_data, dtype=np.int32, mode='r')
        print(f"Validation data: {len(val_data):,} tokens")
    else:
        val_data = None
    
    # Create model
    print("\nInitializing model...")
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta
    )
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay
    )
    
    # Resume from checkpoint if specified
    start_iter = 0
    if args.resume_from:
        start_iter = load_checkpoint(args.resume_from, model, optimizer)
    
    # Training configuration
    config = vars(args)
    
    # Initialize Weights & Biases if enabled
    use_wandb = args.wandb_project is not None
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                config=config,
                name=args.wandb_run_name,
                resume='allow',
                id=args.wandb_run_id
            )
            wandb.watch(model, log='all', log_freq=args.log_interval)
        except ImportError:
            print("Warning: wandb not installed, skipping W&B logging")
            use_wandb = False
    
    # Training loop
    print("\n" + "=" * 60)
    print(f"Starting training from iteration {start_iter}")
    print("=" * 60)
    
    model.train()
    running_loss = 0.0
    start_time = time.time()
    
    for iteration in range(start_iter, args.max_iters):
        # Update learning rate
        lr = get_lr_cosine_schedule(
            iteration,
            args.max_lr,
            args.min_lr,
            args.warmup_iters,
            args.max_iters
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Get batch
        inputs, targets = get_batch(
            train_data,
            args.batch_size,
            args.context_length,
            device
        )
        
        # Forward pass
        logits = model(inputs)
        loss = compute_loss(logits, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        grad_norm = clip_gradients(model.parameters(), args.grad_clip)
        
        # Optimizer step
        optimizer.step()
        
        # Accumulate loss
        running_loss += loss.item()
        
        # Logging
        if (iteration + 1) % args.log_interval == 0:
            avg_loss = running_loss / args.log_interval
            elapsed = time.time() - start_time
            tokens_per_sec = (args.batch_size * args.context_length * args.log_interval) / elapsed
            
            print(f"Iter {iteration + 1}/{args.max_iters} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"LR: {lr:.6f} | "
                  f"Grad: {grad_norm:.4f} | "
                  f"Tokens/s: {tokens_per_sec:.0f}")
            
            if use_wandb:
                wandb.log({
                    'train/loss': avg_loss,
                    'train/lr': lr,
                    'train/grad_norm': grad_norm,
                    'train/tokens_per_sec': tokens_per_sec,
                    'iteration': iteration + 1
                })
            
            running_loss = 0.0
            start_time = time.time()
        
        # Validation
        if val_data is not None and (iteration + 1) % args.eval_interval == 0:
            val_loss = estimate_loss(
                model, val_data, args.batch_size,
                args.context_length, device, args.eval_batches
            )
            print(f"Validation loss: {val_loss:.4f}")
            
            if use_wandb:
                wandb.log({
                    'val/loss': val_loss,
                    'iteration': iteration + 1
                })
        
        # Save checkpoint
        if (iteration + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(
                args.checkpoint_dir,
                f"checkpoint_iter_{iteration + 1}.pt"
            )
            save_checkpoint(model, optimizer, iteration + 1, config, checkpoint_path)
    
    # Save final checkpoint
    final_path = os.path.join(args.checkpoint_dir, "checkpoint_final.pt")
    save_checkpoint(model, optimizer, args.max_iters, config, final_path)
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    
    if use_wandb:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description='Train Transformer Language Model')
    
    # Data arguments
    parser.add_argument('--train-data', type=str, required=True,
                        help='Path to training data (.dat file with memmap)')
    parser.add_argument('--val-data', type=str, default=None,
                        help='Path to validation data')
    
    # Model arguments
    parser.add_argument('--vocab-size', type=int, default=10000,
                        help='Vocabulary size')
    parser.add_argument('--context-length', type=int, default=512,
                        help='Maximum context length')
    parser.add_argument('--d-model', type=int, default=256,
                        help='Model dimension')
    parser.add_argument('--num-layers', type=int, default=6,
                        help='Number of transformer layers')
    parser.add_argument('--num-heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--d-ff', type=int, default=1024,
                        help='Feed-forward dimension')
    parser.add_argument('--rope-theta', type=float, default=10000.0,
                        help='RoPE theta parameter')
    
    # Training arguments
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--max-iters', type=int, default=10000,
                        help='Maximum training iterations')
    parser.add_argument('--max-lr', type=float, default=3e-4,
                        help='Maximum learning rate')
    parser.add_argument('--min-lr', type=float, default=3e-5,
                        help='Minimum learning rate')
    parser.add_argument('--warmup-iters', type=int, default=1000,
                        help='Number of warmup iterations')
    parser.add_argument('--beta1', type=float, default=0.9,
                        help='Adam beta1')
    parser.add_argument('--beta2', type=float, default=0.999,
                        help='Adam beta2')
    parser.add_argument('--eps', type=float, default=1e-8,
                        help='Adam epsilon')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradient clipping max norm')
    
    # Logging arguments
    parser.add_argument('--log-interval', type=int, default=10,
                        help='Log every N iterations')
    parser.add_argument('--eval-interval', type=int, default=500,
                        help='Evaluate every N iterations')
    parser.add_argument('--eval-batches', type=int, default=10,
                        help='Number of batches for evaluation')
    parser.add_argument('--save-interval', type=int, default=1000,
                        help='Save checkpoint every N iterations')
    
    # Checkpoint arguments
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    # Weights & Biases arguments
    parser.add_argument('--wandb-project', type=str, default=None,
                        help='Weights & Biases project name')
    parser.add_argument('--wandb-run-name', type=str, default=None,
                        help='Weights & Biases run name')
    parser.add_argument('--wandb-run-id', type=str, default=None,
                        help='Weights & Biases run ID for resuming')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"Configuration saved to {config_path}")
    
    # Start training
    train(args)


if __name__ == "__main__":
    main()
