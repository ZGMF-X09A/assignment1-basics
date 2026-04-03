"""
Text generation script for Transformer Language Model.

Features:
- Generate completions for user-provided prompts
- Control maximum number of generated tokens
- Temperature scaling for sampling
- Top-p (nucleus) sampling
- Support for multiple generation strategies
"""

import os
import sys
import argparse
import json
import pickle
from typing import Optional, List

import torch
import torch.nn.functional as F
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.model import TransformerLM
from tests.adapters import Tokenizer


def load_tokenizer(vocab_path: str, merges_path: str, special_tokens: Optional[List[str]] = None) -> Tokenizer:
    """
    Load tokenizer from vocabulary and merges files.
    
    Args:
        vocab_path: Path to vocabulary pickle file.
        merges_path: Path to merges pickle file.
        special_tokens: Optional list of special tokens.
    
    Returns:
        Initialized tokenizer.
    """
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    
    with open(merges_path, 'rb') as f:
        merges = pickle.load(f)
    
    if special_tokens is None:
        special_tokens = ["<|endoftext|>"]
    
    tokenizer = Tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)
    return tokenizer


def load_model_from_checkpoint(checkpoint_path: str, device: str = 'cpu') -> TransformerLM:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file.
        device: Device to load model on.
    
    Returns:
        Loaded model.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get('config', {})
    
    # Create model with saved configuration
    model = TransformerLM(
        vocab_size=config.get('vocab_size', 10000),
        context_length=config.get('context_length', 512),
        d_model=config.get('d_model', 256),
        num_layers=config.get('num_layers', 6),
        num_heads=config.get('num_heads', 8),
        d_ff=config.get('d_ff', 1024),
        rope_theta=config.get('rope_theta', 10000.0)
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Trained for {checkpoint.get('iteration', 0)} iterations")
    
    return model


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Apply temperature scaling to logits.
    
    Args:
        logits: Raw logits from model.
        temperature: Temperature value. Higher = more random, lower = more deterministic.
                    temperature=1.0 means no change.
    
    Returns:
        Scaled logits.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return logits / temperature


def top_p_sampling(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Apply top-p (nucleus) sampling to logits.
    
    Args:
        logits: Logits from model of shape (vocab_size,).
        p: Cumulative probability threshold (0 < p <= 1).
    
    Returns:
        Sampled token ID.
    """
    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    
    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    
    # Remove tokens with cumulative probability above the threshold
    sorted_indices_to_remove = cumulative_probs > p
    
    # Keep at least one token
    sorted_indices_to_remove[0] = False
    
    # Set logits of removed tokens to -inf
    sorted_logits[sorted_indices_to_remove] = float('-inf')
    
    # Sample from the filtered distribution
    probs = F.softmax(sorted_logits, dim=-1)
    sampled_sorted_index = torch.multinomial(probs, num_samples=1)
    
    # Map back to original indices
    token_id = sorted_indices[sampled_sorted_index]
    
    return token_id


def greedy_sampling(logits: torch.Tensor) -> torch.Tensor:
    """
    Greedy sampling - select the most likely token.
    
    Args:
        logits: Logits from model of shape (vocab_size,).
    
    Returns:
        Token ID with highest probability.
    """
    return torch.argmax(logits, dim=-1)


def generate(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    device: str = 'cpu',
    eos_token: str = "<|endoftext|>",
    verbose: bool = True
) -> str:
    """
    Generate text completion for a given prompt.
    
    Args:
        model: Trained language model.
        tokenizer: Tokenizer for encoding/decoding.
        prompt: Input text prompt.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (higher = more random).
        top_p: Top-p sampling threshold. If None, uses standard sampling.
        device: Device to run generation on.
        eos_token: End-of-sequence token to stop generation.
        verbose: Whether to print generation progress.
    
    Returns:
        Generated text completion (including prompt).
    """
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    
    # Get EOS token ID
    eos_token_id = tokenizer.byte_to_token_id.get(eos_token.encode('utf-8'))
    
    if verbose:
        print(f"Generating up to {max_new_tokens} tokens...")
        print(f"Temperature: {temperature}, Top-p: {top_p}")
        print(f"Prompt tokens: {input_ids.shape[1]}")
        print("-" * 60)
    
    generated_tokens = []
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            # Get model predictions
            # Only use the last context_length tokens if sequence is too long
            if input_ids.shape[1] > model.context_length:
                input_ids_truncated = input_ids[:, -model.context_length:]
            else:
                input_ids_truncated = input_ids
            
            logits = model(input_ids_truncated)
            
            # Get logits for the last position
            next_token_logits = logits[0, -1, :]
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = apply_temperature(next_token_logits, temperature)
            
            # Sample next token
            if temperature == 0:
                # Greedy decoding
                next_token = greedy_sampling(next_token_logits)
            elif top_p is not None and top_p < 1.0:
                # Top-p sampling
                next_token = top_p_sampling(next_token_logits, top_p)
            else:
                # Standard sampling
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            # Check for EOS token
            if eos_token_id is not None and next_token.item() == eos_token_id:
                if verbose:
                    print(f"\nEOS token encountered at step {step + 1}")
                break
            
            # Append to generated sequence
            generated_tokens.append(next_token.item())
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
            
            # Print progress
            if verbose and (step + 1) % 10 == 0:
                print(f"Generated {step + 1} tokens...", end='\r')
    
    if verbose:
        print(f"\nGenerated {len(generated_tokens)} tokens total")
        print("-" * 60)
    
    # Decode the full sequence
    all_token_ids = input_ids[0].cpu().tolist()
    generated_text = tokenizer.decode(all_token_ids)
    
    return generated_text


def interactive_generation(
    model: TransformerLM,
    tokenizer: Tokenizer,
    device: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: Optional[float] = None
):
    """
    Interactive text generation mode.
    
    Args:
        model: Trained language model.
        tokenizer: Tokenizer.
        device: Device to use.
        max_new_tokens: Maximum tokens to generate per prompt.
        temperature: Sampling temperature.
        top_p: Top-p threshold.
    """
    print("\n" + "=" * 60)
    print("Interactive Generation Mode")
    print("=" * 60)
    print("Enter prompts to generate completions.")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'config' to see current settings.")
    print("=" * 60 + "\n")
    
    while True:
        try:
            prompt = input("Prompt: ")
            
            if prompt.lower() in ['quit', 'exit']:
                print("Exiting...")
                break
            
            if prompt.lower() == 'config':
                print(f"\nCurrent settings:")
                print(f"  Max new tokens: {max_new_tokens}")
                print(f"  Temperature: {temperature}")
                print(f"  Top-p: {top_p}")
                print()
                continue
            
            if not prompt.strip():
                continue
            
            print()
            generated_text = generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                device=device,
                verbose=True
            )
            
            print("\nGenerated text:")
            print("-" * 60)
            print(generated_text)
            print("-" * 60)
            print()
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description='Generate text with Transformer Language Model')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--vocab-path', type=str, required=True,
                        help='Path to vocabulary pickle file')
    parser.add_argument('--merges-path', type=str, required=True,
                        help='Path to merges pickle file')
    
    # Generation arguments
    parser.add_argument('--prompt', type=str, default=None,
                        help='Input prompt for generation')
    parser.add_argument('--max-new-tokens', type=int, default=100,
                        help='Maximum number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature (0 = greedy, >1 = more random)')
    parser.add_argument('--top-p', type=float, default=None,
                        help='Top-p (nucleus) sampling threshold (0 < p <= 1)')
    
    # Mode arguments
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode')
    parser.add_argument('--prompts-file', type=str, default=None,
                        help='File with multiple prompts (one per line)')
    parser.add_argument('--output-file', type=str, default=None,
                        help='File to save generated outputs')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # Device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    print(f"Using device: {device}")
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(args.vocab_path, args.merges_path)
    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    
    # Load model
    print("Loading model...")
    model = load_model_from_checkpoint(args.checkpoint, device)
    print()
    
    # Interactive mode
    if args.interactive:
        interactive_generation(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p
        )
        return
    
    # Batch mode from file
    if args.prompts_file:
        print(f"Reading prompts from {args.prompts_file}")
        with open(args.prompts_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
        
        outputs = []
        for i, prompt in enumerate(prompts):
            print(f"\n{'=' * 60}")
            print(f"Prompt {i + 1}/{len(prompts)}")
            print(f"{'=' * 60}")
            print(f"Input: {prompt}")
            print()
            
            generated_text = generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
                verbose=True
            )
            
            print("\nOutput:")
            print(generated_text)
            
            outputs.append({
                'prompt': prompt,
                'generated': generated_text
            })
        
        # Save outputs if requested
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump(outputs, f, indent=2, ensure_ascii=False)
            print(f"\n\nOutputs saved to {args.output_file}")
        
        return
    
    # Single prompt mode
    if args.prompt:
        print("Generating from single prompt...")
        print(f"Prompt: {args.prompt}\n")
        
        generated_text = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
            verbose=True
        )
        
        print("\nGenerated text:")
        print("=" * 60)
        print(generated_text)
        print("=" * 60)
        
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(generated_text)
            print(f"\nOutput saved to {args.output_file}")
        
        return
    
    # No mode specified
    print("Error: Please specify a generation mode:")
    print("  --prompt <text>           Generate from a single prompt")
    print("  --prompts-file <path>     Generate from multiple prompts in a file")
    print("  --interactive             Run in interactive mode")


if __name__ == "__main__":
    main()
