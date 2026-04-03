"""
Transformer Language Model Implementation
Consolidated model components including all layers and modules.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from einops import rearrange


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, d_model: int, eps: float = 1e-5):
        """
        Args:
            d_model: Dimensionality of the input features.
            eps: Small constant for numerical stability.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., d_model).
        
        Returns:
            Normalized tensor of the same shape as input.
        """
        # Calculate RMS: sqrt(mean(x^2) + eps)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        return x / rms * self.weight


class RoPE(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    
    def __init__(self, d_k: int, theta: float = 10000.0, max_seq_len: int = 2048):
        """
        Args:
            d_k: Dimensionality of the key/query vectors.
            theta: Temperature parameter for frequency calculation.
            max_seq_len: Maximum sequence length for pre-computation.
        """
        super().__init__()
        self.d_k = d_k
        self.theta = theta
        self.max_seq_len = max_seq_len
        
        # Precompute frequency basis
        freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
        self.register_buffer('freqs', freqs)
    
    def forward(
        self,
        x: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply RoPE to input tensor.
        
        Args:
            x: Input tensor of shape (..., seq_len, d_k).
            token_positions: Optional position indices of shape (..., seq_len).
                           If None, uses sequential positions [0, 1, 2, ...].
        
        Returns:
            Tensor with RoPE applied, same shape as input.
        """
        seq_len = x.shape[-2]
        
        # Generate position indices if not provided
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device)
            # Add batch dimensions if needed
            for _ in range(x.dim() - 2):
                token_positions = token_positions.unsqueeze(0)
        
        # Expand positions to match x's dimensions
        positions = token_positions.float()
        n_extra_dims = x.dim() - token_positions.dim() - 1
        for _ in range(n_extra_dims):
            positions = positions.unsqueeze(-2)
        positions = positions.unsqueeze(-1)
        
        # Expand freqs for broadcasting
        freqs_shape = [1] * (x.dim() - 1) + [self.d_k // 2]
        freqs = self.freqs.view(freqs_shape)
        
        # Calculate rotation angles
        emb = positions * freqs
        cos_emb = torch.cos(emb)
        sin_emb = torch.sin(emb)
        
        # Apply rotation
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        
        rotated_even = x_even * cos_emb - x_odd * sin_emb
        rotated_odd = x_even * sin_emb + x_odd * cos_emb
        
        # Interleave results
        result = torch.zeros_like(x)
        result[..., ::2] = rotated_even
        result[..., 1::2] = rotated_odd
        
        return result


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention."""
    
    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            Q: Query tensor of shape (..., queries, d_k).
            K: Key tensor of shape (..., keys, d_k).
            V: Value tensor of shape (..., values, d_v).
            mask: Optional boolean mask of shape (..., queries, keys).
        
        Returns:
            Attention output of shape (..., queries, d_v).
        """
        d_k = Q.shape[-1]
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # Compute weighted sum of values
        output = torch.matmul(attn_weights, V)
        
        return output


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with optional RoPE."""
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        max_seq_len: int = 2048
    ):
        """
        Args:
            d_model: Model dimensionality.
            num_heads: Number of attention heads.
            use_rope: Whether to use Rotary Position Embedding.
            rope_theta: RoPE theta parameter.
            max_seq_len: Maximum sequence length.
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.use_rope = use_rope
        
        # Projection layers
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model, bias=False)
        
        # RoPE if enabled
        if use_rope:
            self.rope = RoPE(self.d_k, theta=rope_theta, max_seq_len=max_seq_len)
        
        # Attention mechanism
        self.attention = ScaledDotProductAttention()
    
    def forward(
        self,
        x: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).
            token_positions: Optional position indices of shape (batch_size, seq_len).
        
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model).
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)  # (batch, seq_len, d_model)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = rearrange(q, 'b s (h d) -> b h s d', h=self.num_heads)
        k = rearrange(k, 'b s (h d) -> b h s d', h=self.num_heads)
        v = rearrange(v, 'b s (h d) -> b h s d', h=self.num_heads)
        
        # Apply RoPE if enabled
        if self.use_rope:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        
        # Create causal mask
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
        
        # Compute attention
        attn_out = self.attention(q, k, v, mask)
        
        # Merge heads
        attn_out = rearrange(attn_out, 'b h s d -> b s (h d)')
        
        # Output projection
        output = self.output_proj(attn_out)
        
        return output


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""
    
    def __init__(self, d_model: int, d_ff: int):
        """
        Args:
            d_model: Model dimensionality (input/output).
            d_ff: Hidden layer dimensionality.
        """
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., d_model).
        
        Returns:
            Output tensor of shape (..., d_model).
        """
        # SwiGLU: W2(SiLU(W1(x)) * W3(x))
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE-based attention and SwiGLU FFN."""
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        max_seq_len: int = 2048,
        eps: float = 1e-5
    ):
        """
        Args:
            d_model: Model dimensionality.
            num_heads: Number of attention heads.
            d_ff: Feed-forward hidden dimension.
            rope_theta: RoPE theta parameter.
            max_seq_len: Maximum sequence length.
            eps: Layer norm epsilon.
        """
        super().__init__()
        
        # Pre-norm architecture
        self.ln1 = RMSNorm(d_model, eps=eps)
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, use_rope=True,
            rope_theta=rope_theta, max_seq_len=max_seq_len
        )
        
        self.ln2 = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLU(d_model, d_ff)
    
    def forward(
        self,
        x: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).
            token_positions: Optional position indices.
        
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model).
        """
        # Attention sub-layer with residual
        x = x + self.attn(self.ln1(x), token_positions)
        
        # FFN sub-layer with residual
        x = x + self.ffn(self.ln2(x))
        
        return x


class TransformerLM(nn.Module):
    """Transformer Language Model."""
    
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        eps: float = 1e-5
    ):
        """
        Args:
            vocab_size: Size of the vocabulary.
            context_length: Maximum context length.
            d_model: Model dimensionality.
            num_layers: Number of transformer layers.
            num_heads: Number of attention heads.
            d_ff: Feed-forward hidden dimension.
            rope_theta: RoPE theta parameter.
            eps: Layer norm epsilon.
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Token embeddings
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model, num_heads, d_ff,
                rope_theta=rope_theta,
                max_seq_len=context_length,
                eps=eps
            )
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.ln_final = RMSNorm(d_model, eps=eps)
        
        # Output projection (language model head)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying (optional but common practice)
        # self.lm_head.weight = self.token_embeddings.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights with small random values."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            input_ids: Token indices of shape (batch_size, seq_len).
            token_positions: Optional position indices.
        
        Returns:
            Logits of shape (batch_size, seq_len, vocab_size).
        """
        batch_size, seq_len = input_ids.shape
        assert seq_len <= self.context_length, \
            f"Sequence length {seq_len} exceeds context length {self.context_length}"
        
        # Token embeddings
        x = self.token_embeddings(input_ids)
        
        # Generate sequential positions if not provided
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=input_ids.device)
            token_positions = token_positions.unsqueeze(0).expand(batch_size, -1)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, token_positions)
        
        # Final normalization
        x = self.ln_final(x)
        
        # Project to vocabulary
        logits = self.lm_head(x)
        
        return logits
    
    def get_num_params(self, non_embedding: bool = False):
        """
        Return the number of parameters in the model.
        
        Args:
            non_embedding: If True, exclude embedding parameters.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_embeddings.weight.numel()
        return n_params


def count_parameters(model: nn.Module) -> int:
    """Count the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model creation
    model = TransformerLM(
        vocab_size=10000,
        context_length=512,
        d_model=256,
        num_layers=6,
        num_heads=8,
        d_ff=1024,
        rope_theta=10000.0
    )
    
    print(f"Model created with {count_parameters(model):,} parameters")
    
    # Test forward pass
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, 10000, (batch_size, seq_len))
    
    with torch.no_grad():
        logits = model(input_ids)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print("Model test passed!")
