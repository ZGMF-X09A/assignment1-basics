from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Union, Optional

import regex as re
import time

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def to_bytes_tuple(word: str) -> Tuple[bytes]:
        l = list(tuple(word.encode("utf-8")))
        l = [bytes([x]) for x in l]
        return tuple(l)


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """

    # 矩阵乘法: (..., d_in) @ (d_in, d_out) -> (..., d_out)
    # FLOPs = 2 * batch_size * d_in * d_out
    # 其中 batch_size 是 ... 展开后的所有前导维度的乘积
    return torch.matmul(in_features, weights.T)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """

    return weights[token_ids]


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    
    # 矩阵乘法 1: (..., d_model) @ (d_model, d_ff) -> (..., d_ff)
    # FLOPs = 2 * batch_size * d_model * d_ff
    cond = run_silu(torch.matmul(in_features, w1_weight.T))
    
    # 矩阵乘法 2: (..., d_model) @ (d_model, d_ff) -> (..., d_ff)
    # FLOPs = 2 * batch_size * d_model * d_ff
    gate = torch.matmul(in_features, w3_weight.T)
    
    # 矩阵乘法 3: (..., d_ff) @ (d_ff, d_model) -> (..., d_model)
    # FLOPs = 2 * batch_size * d_ff * d_model
    # SwiGLU 总 FLOPs = 2 * batch_size * d_model * d_ff * 3
    return torch.matmul(cond * gate, w2_weight.T)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    d_k = Q.shape[-1]  # d_k: Dimensionality of the key/query vectors

    # Compute the dot product between Q and K^T
    # 矩阵乘法: (..., queries, d_k) @ (..., d_k, keys) -> (..., queries, keys)
    # FLOPs = 2 * batch_size * num_heads * queries * d_k * keys
    # scores: (..., queries, keys)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

    # Apply the mask (if provided) by setting masked positions to a very large negative value
    if mask is not None:
        # Masked scores: (..., queries, keys)
        scores = scores.masked_fill(~mask, float('-inf'))

    # Apply the softmax to get the attention weights
    # attention_weights: (..., queries, keys)
    attention_weights = torch.softmax(scores, dim=-1)

    # Compute the output by multiplying the attention weights with V
    # 矩阵乘法: (..., queries, keys) @ (..., keys, d_v) -> (..., queries, d_v)
    # FLOPs = 2 * batch_size * num_heads * queries * keys * d_v
    # Attention 总 FLOPs = 2 * batch_size * num_heads * queries * d_k * keys + 2 * batch_size * num_heads * queries * keys * d_v
    # output: (..., queries, d_v)
    output = torch.matmul(attention_weights, V)

    return output


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    from einops import rearrange
    
    d_k, d_in = q_proj_weight.shape
    d_v = v_proj_weight.shape[0]

    # 1. 投影到 Q, K, V
    # in_features: (batch, seq_len, d_in) -> q/k/v: (batch, seq_len, d_k/d_v)
    
    # 矩阵乘法 1: (batch, seq_len, d_in) @ (d_in, d_k) -> (batch, seq_len, d_k)
    # FLOPs = 2 * batch * seq_len * d_in * d_k
    q = torch.matmul(in_features, q_proj_weight.T)  # (batch, seq_len, d_k)
    
    # 矩阵乘法 2: (batch, seq_len, d_in) @ (d_in, d_k) -> (batch, seq_len, d_k)
    # FLOPs = 2 * batch * seq_len * d_in * d_k
    k = torch.matmul(in_features, k_proj_weight.T)  # (batch, seq_len, d_k)
    
    # 矩阵乘法 3: (batch, seq_len, d_in) @ (d_in, d_v) -> (batch, seq_len, d_v)
    # FLOPs = 2 * batch * seq_len * d_in * d_v
    v = torch.matmul(in_features, v_proj_weight.T)  # (batch, seq_len, d_v)

    # 2. 重排维度以分离多个头
    # 将 d_k 拆分为 (num_heads, d_k_per_head)，其中 d_k_per_head = d_k // num_heads
    # (batch, seq_len, d_k) -> (batch, num_heads, seq_len, d_k_per_head)
    q = rearrange(q, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)
    k = rearrange(k, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)
    v = rearrange(v, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)

    # 3. 因果遮罩（用于自回归语言模型）
    # 防止当前位置关注未来位置的信息
    seq_len = q.shape[2]
    mask = torch.tril(torch.ones(seq_len, seq_len)).bool()  # 下三角矩阵
    
    # 4. 多头注意力计算
    # 输入: (batch, num_heads, seq_len, d_head)
    # 输出: (batch, num_heads, seq_len, d_head)
    attn_out = run_scaled_dot_product_attention(q, k, v, mask)

    # 5. 合并多个头的输出
    # (batch, num_heads, seq_len, d_head) -> (batch, seq_len, d_v)
    # 其中 d_v = num_heads * d_head
    attn_out = rearrange(attn_out, 'batch heads seq d_head -> batch seq (heads d_head)')

    # 6. 输出投影
    # 矩阵乘法 4: (batch, seq_len, d_v) @ (d_v, d_model) -> (batch, seq_len, d_model)
    # FLOPs = 2 * batch * seq_len * d_v * d_model
    # 
    # MHA 总 FLOPs = 2 * batch * seq_len * (d_in * d_k * 2 + d_in * d_v) [QKV投影]
    #              + 2 * batch * num_heads * seq_len * seq_len * d_head [Q@K^T]
    #              + 2 * batch * num_heads * seq_len * seq_len * d_head [Attn@V]
    #              + 2 * batch * seq_len * d_v * d_model [输出投影]
    output = torch.matmul(attn_out, o_proj_weight.T)

    return output


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    from einops import rearrange
    
    d_k, d_in = q_proj_weight.shape
    d_v = v_proj_weight.shape[0]
    seq_len = in_features.shape[-2]

    # 1. 投影到 Q, K, V
    # in_features: (batch, seq_len, d_in) -> q/k/v: (batch, seq_len, d_k/d_v)
    
    # 矩阵乘法 1: (batch, seq_len, d_in) @ (d_in, d_k) -> (batch, seq_len, d_k)
    # FLOPs = 2 * batch * seq_len * d_in * d_k
    q = torch.matmul(in_features, q_proj_weight.T)  # (batch, seq_len, d_k)
    
    # 矩阵乘法 2: (batch, seq_len, d_in) @ (d_in, d_k) -> (batch, seq_len, d_k)
    # FLOPs = 2 * batch * seq_len * d_in * d_k
    k = torch.matmul(in_features, k_proj_weight.T)  # (batch, seq_len, d_k)
    
    # 矩阵乘法 3: (batch, seq_len, d_in) @ (d_in, d_v) -> (batch, seq_len, d_v)
    # FLOPs = 2 * batch * seq_len * d_in * d_v
    v = torch.matmul(in_features, v_proj_weight.T)  # (batch, seq_len, d_v)

    # 2. 重排维度以分离多个头
    # 将特征维度拆分为 (num_heads, d_head)，其中 d_head = d_k // num_heads
    # (batch, seq_len, d_k) -> (batch, num_heads, seq_len, d_head)
    q = rearrange(q, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)
    k = rearrange(k, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)
    v = rearrange(v, 'batch seq (heads d_head) -> batch heads seq d_head', heads=num_heads)

    # 3. 应用旋转位置编码（RoPE）
    # RoPE 为 Q 和 K 添加位置信息，使模型能够理解 token 的相对位置
    # 只对 Q 和 K 应用，V 不需要位置信息
    if token_positions is not None:
        d_head = d_k // num_heads
        # 对每个头的 Q 和 K 应用 RoPE
        # 输入/输出: (batch, num_heads, seq_len, d_head)
        q = run_rope(d_head, theta, seq_len, q, token_positions)
        k = run_rope(d_head, theta, seq_len, k, token_positions)

    # 4. 因果遮罩（用于自回归语言模型）
    # 确保位置 i 只能关注位置 <= i 的信息，不能看到未来
    mask = torch.tril(torch.ones(seq_len, seq_len)).bool()  # 下三角矩阵
    
    # 5. 多头注意力计算
    # 输入: (batch, num_heads, seq_len, d_head)
    # 输出: (batch, num_heads, seq_len, d_head)
    attn_out = run_scaled_dot_product_attention(q, k, v, mask)

    # 6. 合并多个头的输出
    # (batch, num_heads, seq_len, d_head) -> (batch, seq_len, d_v)
    # 将所有头的输出拼接在特征维度上
    attn_out = rearrange(attn_out, 'batch heads seq d_head -> batch seq (heads d_head)')

    # 7. 输出投影
    # 矩阵乘法 4: (batch, seq_len, d_v) @ (d_v, d_model) -> (batch, seq_len, d_model)
    # FLOPs = 2 * batch * seq_len * d_v * d_model
    # 
    # MHA+RoPE 总 FLOPs = 2 * batch * seq_len * (d_in * d_k * 2 + d_in * d_v) [QKV投影]
    #                   + RoPE 计算开销（旋转变换）
    #                   + 2 * batch * num_heads * seq_len * seq_len * d_head [Q@K^T]
    #                   + 2 * batch * num_heads * seq_len * seq_len * d_head [Attn@V]
    #                   + 2 * batch * seq_len * d_v * d_model [输出投影]
    output = torch.matmul(attn_out, o_proj_weight.T)

    return output


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE (Rotary Position Embedding) for a given input tensor.
    RoPE 通过旋转变换为每个位置的 token 添加位置信息。

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter (typically 10000.0).
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    from einops import repeat
    
    # 1. 计算频率基（frequency basis）
    # 对于维度 d_k，我们将其分成 d_k/2 对，每对使用不同的频率
    # freqs: (d_k // 2,) - 每对维度的旋转频率
    freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
    
    # 2. 处理不同的输入形状
    # token_positions: (batch, seq_len) 或 (..., seq_len)
    # in_query_or_key: (batch, seq_len, d_k) 或 (batch, heads, seq_len, d_k)
    
    # 确定需要插入多少个额外维度（如 heads 维度）
    n_extra_dims = in_query_or_key.dim() - token_positions.dim() - 1  # -1 for d_k dimension
    
    # 3. 扩展 token_positions 以匹配 in_query_or_key 的形状
    positions = token_positions.float()
    for _ in range(n_extra_dims):
        # 为 heads 等中间维度插入单例维度
        positions = positions.unsqueeze(-2)  # (batch, 1, seq_len)
    positions = positions.unsqueeze(-1)  # (batch, [heads,] seq_len, 1)
    
    # 4. 扩展 freqs 以便广播
    # freqs: (d_k // 2,) -> (1, [1,] 1, d_k // 2)
    freqs_shape = [1] * (in_query_or_key.dim() - 1) + [d_k // 2]
    freqs = freqs.view(freqs_shape)
    
    # 5. 计算位置编码：位置 × 频率
    # positions: (batch, [heads,] seq_len, 1)
    # freqs: (1, [1,] 1, d_k // 2)
    # emb: (batch, [heads,] seq_len, d_k // 2) - 每个位置和维度对的旋转角度
    emb = positions * freqs
    
    # 6. 计算旋转矩阵的 cos 和 sin 分量
    cos_emb = torch.cos(emb)  # (batch, [heads,] seq_len, d_k // 2)
    sin_emb = torch.sin(emb)  # (batch, [heads,] seq_len, d_k // 2)
    
    # 7. 应用旋转变换
    # RoPE 将特征维度两两配对，对每对应用 2D 旋转
    # 分离偶数和奇数维度：[x0, x1, x2, x3, ...] -> [x0, x2, ...] 和 [x1, x3, ...]
    x_even = in_query_or_key[..., ::2]   # 偶数索引: (batch, [heads,] seq_len, d_k // 2)
    x_odd = in_query_or_key[..., 1::2]   # 奇数索引: (batch, [heads,] seq_len, d_k // 2)
    
    # 应用 2D 旋转公式：
    # [x_even']   [cos  -sin]   [x_even]
    # [x_odd' ] = [sin   cos] × [x_odd ]
    rotated_even = x_even * cos_emb - x_odd * sin_emb
    rotated_odd = x_even * sin_emb + x_odd * cos_emb
    
    # 8. 重新组合维度
    # 将旋转后的偶数和奇数维度交错放回原始顺序
    result = torch.zeros_like(in_query_or_key)
    result[..., ::2] = rotated_even   # 放回偶数位置
    result[..., 1::2] = rotated_odd   # 放回奇数位置
    
    return result


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    # Pre-norm architecture:
    # 1. LayerNorm -> Attention -> Add residual
    # 2. LayerNorm -> FFN -> Add residual
    
    batch_size, seq_len, _ = in_features.shape
    # Generate token positions for RoPE
    token_positions = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    
    # First sub-layer: Attention with residual
    normalized_features = run_rmsnorm(d_model, 1e-5, weights['ln1.weight'], in_features)
    attn_output = run_multihead_self_attention_with_rope(
        d_model, num_heads, max_seq_len, theta,
        weights['attn.q_proj.weight'],
        weights['attn.k_proj.weight'],
        weights['attn.v_proj.weight'],
        weights['attn.output_proj.weight'],
        normalized_features,
        token_positions
    )
    x = in_features + attn_output  # Residual connection

    # Second sub-layer: FFN with residual
    normalized_x = run_rmsnorm(d_model, 1e-5, weights['ln2.weight'], x)
    ffn_output = run_swiglu(
        d_model, d_ff,
        weights['ffn.w1.weight'],
        weights['ffn.w2.weight'],
        weights['ffn.w3.weight'],
        normalized_x
    )
    output = x + ffn_output  # Residual connection

    return output


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """
    Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    batch_size, sequence_length = in_indices.shape

    # Token embedding lookup
    embedded = run_embedding(vocab_size, d_model, weights['token_embeddings.weight'], in_indices)

    # Pass through transformer layers
    for layer in range(num_layers):
        embedded = run_transformer_block(
            d_model, num_heads, d_ff, context_length, rope_theta,
            {
                'attn.q_proj.weight': weights[f'layers.{layer}.attn.q_proj.weight'],
                'attn.k_proj.weight': weights[f'layers.{layer}.attn.k_proj.weight'],
                'attn.v_proj.weight': weights[f'layers.{layer}.attn.v_proj.weight'],
                'attn.output_proj.weight': weights[f'layers.{layer}.attn.output_proj.weight'],
                'ln1.weight': weights[f'layers.{layer}.ln1.weight'],
                'ffn.w1.weight': weights[f'layers.{layer}.ffn.w1.weight'],
                'ffn.w2.weight': weights[f'layers.{layer}.ffn.w2.weight'],
                'ffn.w3.weight': weights[f'layers.{layer}.ffn.w3.weight'],
                'ln2.weight': weights[f'layers.{layer}.ln2.weight']
            },
            embedded
        )

    # Final layer normalization
    embedded = run_rmsnorm(d_model, 1e-5, weights['ln_final.weight'], embedded)

    # Output projection to vocabulary size
    # 矩阵乘法: (batch, seq_len, d_model) @ (d_model, vocab_size) -> (batch, seq_len, vocab_size)
    # FLOPs = 2 * batch * seq_len * d_model * vocab_size
    # 
    # Transformer LM 总 FLOPs = Token Embedding (查表，无乘法)
    #                         + num_layers × TransformerBlock FLOPs
    #                         + 2 * batch * seq_len * d_model * vocab_size [LM Head]
    # 
    # 其中每个 TransformerBlock = MHA + FFN
    # MHA ≈ 2 * batch * seq_len * (4 * d_model^2 + 4 * d_model * seq_len)
    # FFN ≈ 2 * batch * seq_len * d_model * d_ff * 3
    logits = torch.matmul(embedded, weights['lm_head.weight'].T)

    return logits


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    # return in_features / torch.sqrt(torch.mean(in_features ** 2, dim=-1, keepdim=True) + eps)
    x = in_features
    square = in_features ** 2
    mean = torch.mean(square, dim=-1, keepdim=True)
    rms = torch.sqrt(mean + eps)
    return x / rms * weights


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    return in_features * torch.sigmoid(in_features)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    import numpy as np
    
    # 计算可以采样的最大起始位置
    # 我们需要 context_length 个输入 token 和 1 个目标 token
    # 所以需要至少 context_length + 1 个连续的 token
    max_start_idx = len(dataset) - context_length
    
    # 随机采样 batch_size 个起始位置
    # 每个位置是一个序列的开始索引
    start_indices = np.random.randint(0, max_start_idx, size=batch_size)
    
    # 初始化输入和标签张量
    # inputs: (batch_size, context_length)
    # labels: (batch_size, context_length)
    inputs = torch.zeros((batch_size, context_length), dtype=torch.long)
    labels = torch.zeros((batch_size, context_length), dtype=torch.long)
    
    # 为每个样本填充数据
    for i, start_idx in enumerate(start_indices):
        # 输入序列: dataset[start_idx : start_idx + context_length]
        # 标签序列: dataset[start_idx + 1 : start_idx + context_length + 1]
        # 
        # 例如: 如果 context_length = 3
        # dataset = [0, 1, 2, 3, 4, 5, ...]
        # start_idx = 1
        # inputs[i] = [1, 2, 3]  (索引 1, 2, 3)
        # labels[i] = [2, 3, 4]  (索引 2, 3, 4)
        # 
        # 这样，模型学习的是：给定 [1, 2, 3]，预测 [2, 3, 4]
        # 即在每个位置预测下一个 token
        inputs[i] = torch.from_numpy(dataset[start_idx : start_idx + context_length].astype(np.int64))
        labels[i] = torch.from_numpy(dataset[start_idx + 1 : start_idx + context_length + 1].astype(np.int64))
    
    # 将张量移动到指定设备
    inputs = inputs.to(device)
    labels = labels.to(device)
    
    return inputs, labels


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    # Subtract the maximum value along the specified dimension for numerical stability
    max_vals = torch.max(in_features, dim=dim, keepdim=True).values
    stabilized_inputs = in_features - max_vals

    # Compute the exponentials
    exp_inputs = torch.exp(stabilized_inputs)

    # Compute the sum of exponentials along the specified dimension
    sum_exp = torch.sum(exp_inputs, dim=dim, keepdim=True)

    # Normalize by dividing the exponentials by their sum
    softmax_output = exp_inputs / sum_exp

    return softmax_output


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    # 1. 计算 log-softmax（数值稳定版本）
    # log(softmax(x_i)) = log(exp(x_i) / Σexp(x_j))
    #               = x_i - log(Σexp(x_j))
    #               = x_i - logsumexp(x)
    # (batch_size, vocab_size) -> (batch_size, vocab_size)
    # 避免直接计算 softmax 再取 log，防止数值下溢
    log_softmax = inputs - inputs.logsumexp(dim=1, keepdim=True)
    
    # 2. 提取目标类别的对数概率
    # gather 操作: 对于每个样本 i，提取 log_softmax[i, targets[i]]
    # targets.unsqueeze(1): (batch_size,) -> (batch_size, 1)
    # gather 结果: (batch_size, 1) -> squeeze -> (batch_size,)
    target_log_probs = log_softmax.gather(1, targets.unsqueeze(1)).squeeze(1)
    
    # 3. 计算平均负对数似然损失
    # CrossEntropy = -mean(log(p_target))
    # scalar
    loss = -target_log_probs.mean()
    
    return loss


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    # 将可迭代对象转为列表，以便多次遍历
    params_list = list(parameters)
    
    # 过滤出有梯度的参数
    params_with_grad = [p for p in params_list if p.grad is not None]
    
    if not params_with_grad:
        return  # 没有梯度，无需裁剪
    
    # 步骤 1: 计算所有梯度的总 L2 范数
    # 总范数 = sqrt(sum(||grad_i||^2 for all parameters))
    total_norm = torch.sqrt(
        sum(torch.sum(p.grad.data ** 2) for p in params_with_grad)
    )
    
    # 步骤 2: 计算裁剪系数
    # 如果总范数超过最大值，需要按比例缩小所有梯度
    # clip_coef = max_norm / (total_norm + eps)
    # eps 防止除零
    clip_coef = max_l2_norm / (total_norm + 1e-6)
    
    # 步骤 3: 只在需要时进行裁剪（total_norm > max_l2_norm）
    # 如果 total_norm <= max_l2_norm，则 clip_coef >= 1，不需要裁剪
    if clip_coef < 1.0:
        # 对所有梯度进行原地缩放
        for p in params_with_grad:
            p.grad.data.mul_(clip_coef)


def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    
    AdamW (Adam with decoupled Weight decay) 改进了 Adam 优化器中权重衰减的实现方式。
    
    关键区别：
    - Adam: 将权重衰减作为 L2 正则化加到梯度上
    - AdamW: 将权重衰减与梯度更新解耦，直接应用到参数上
    
    参考论文: "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019)
    """
    class AdamW(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
            """
            初始化 AdamW 优化器
            
            Args:
                params: 待优化的参数（可迭代对象）
                lr: 学习率（默认: 1e-3）
                betas: 用于计算梯度及其平方的移动平均的系数 (beta1, beta2)（默认: (0.9, 0.999)）
                eps: 添加到分母以提高数值稳定性的项（默认: 1e-8）
                weight_decay: 权重衰减系数（默认: 1e-2）
            """
            # 参数验证
            if not 0.0 <= lr:
                raise ValueError(f"Invalid learning rate: {lr}")
            if not 0.0 <= eps:
                raise ValueError(f"Invalid epsilon value: {eps}")
            if not 0.0 <= betas[0] < 1.0:
                raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
            if not 0.0 <= betas[1] < 1.0:
                raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
            
            defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            super(AdamW, self).__init__(params, defaults)

        def step(self, closure=None):
            """
            执行单次优化步骤
            
            Args:
                closure: 一个重新评估模型并返回损失的闭包（可选）
                
            Returns:
                损失值（如果提供了 closure）
            """
            loss = None
            if closure is not None:
                loss = closure()

            # 遍历所有参数组
            for group in self.param_groups:
                for p in group['params']:
                    # 跳过没有梯度的参数
                    if p.grad is None:
                        continue
                    
                    # ===== 关键：AdamW 的权重衰减 =====
                    # 在 Adam 更新之前直接对参数应用权重衰减
                    # w = w * (1 - lr * λ)，其中 λ 是 weight_decay
                    # 这是 AdamW 与 Adam 的核心区别！
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])

                    # 获取参数特定的状态
                    state = self.state[p]

                    # 状态初始化（第一次更新该参数时）
                    if len(state) == 0:
                        state['step'] = 0
                        # m_t: 梯度的一阶矩估计（动量）
                        state['exp_avg'] = torch.zeros_like(p.data)
                        # v_t: 梯度平方的二阶矩估计（RMSProp 项）
                        state['exp_avg_sq'] = torch.zeros_like(p.data)
                    
                    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                    beta1, beta2 = group['betas']
                    step_size = group['lr']
                    eps = group['eps']

                    # 更新步数
                    state['step'] += 1
                    grad = p.grad.data

                    # ===== Adam 更新规则 =====
                    # 更新一阶矩估计: m_t = β₁ * m_{t-1} + (1 - β₁) * g_t
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    
                    # 更新二阶矩估计: v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                    # 计算分母: √v_t + ε
                    denom = exp_avg_sq.sqrt().add_(eps)
                    
                    # ===== 偏差校正 =====
                    # 因为 m_0 = 0, v_0 = 0，需要校正初期的偏差
                    # ĥat{m}_t = m_t / (1 - β₁ᵗ)
                    # ĥat{v}_t = v_t / (1 - β₂ᵗ)
                    bias_correction1 = 1 - beta1 ** state['step']
                    bias_correction2 = 1 - beta2 ** state['step']
                    step_size = step_size * (bias_correction2 ** 0.5) / bias_correction1

                    # ===== 参数更新 =====
                    # θ_t = θ_{t-1} - α * ĥat{m}_t / (√ĥat{v}_t + ε)
                    p.data.addcdiv_(exp_avg, denom, value=-step_size)

            return loss
    
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    import math
    
    # Phase 1: Linear warmup (0 to warmup_iters)
    if it < warmup_iters:
        # Warm-up: linear increase from 0 to max_learning_rate
        return (it / warmup_iters) * max_learning_rate
    
    # Phase 2: Cosine annealing (warmup_iters to cosine_cycle_iters)
    elif it <= cosine_cycle_iters:
        # Calculate time elapsed since warmup ended
        t = it - warmup_iters
        # Total duration of cosine annealing phase
        T = cosine_cycle_iters - warmup_iters
        # Cosine annealing formula:
        # lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π * t / T))
        cos_value = math.cos(math.pi * t / T)
        return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + cos_value)
    
    # Phase 3: Post-annealing, maintain minimum learning rate
    else:
        return min_learning_rate


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    # 创建包含所有训练状态的字典
    checkpoint = {
        'model_state_dict': model.state_dict(),      # 模型参数
        'optimizer_state_dict': optimizer.state_dict(),  # 优化器状态（动量、学习率等）
        'iteration': iteration,                       # 当前训练迭代数
    }
    
    # 保存 checkpoint
    # torch.save 可以接受文件路径或文件对象
    torch.save(checkpoint, out)


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    # 加载 checkpoint 文件
    # torch.load 可以接受文件路径或文件对象
    checkpoint = torch.load(src)
    
    # 恢复模型参数
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 恢复优化器状态
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 返回训练迭代数
    return checkpoint['iteration']


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    return Tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)

class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        """
        Construct a BPE tokenizer from a given vocabulary, list of merges, and (optionally) special tokens.
        
        Args:
            vocab: A dictionary mapping token IDs to their byte representations.
            merges: A list of tuples representing BPE merge operations.
            special_tokens: Optional list of strings that should be treated as unbreakable tokens.
        """
        self.vocab = vocab
        self.byte_to_token_id = {v: k for k, v in vocab.items()}
        self.merges = merges

        self.bpe_ranks = dict(zip(merges, range(len(merges))))
            
        # Handle special tokens
        self.special_tokens = special_tokens or []
        self.special_token_bytes = [token.encode("utf-8") for token in self.special_tokens]
        
        # Ensure special tokens are in the vocabulary
        for token_bytes in self.special_token_bytes:
            if token_bytes not in self.byte_to_token_id:
                # Add to vocab if not already present
                new_id = len(self.vocab)
                self.vocab[new_id] = token_bytes
                self.byte_to_token_id[token_bytes] = new_id

    def encode(self, text: str) -> list[int]:
        """
        Encode an input text string into a sequence of token IDs.
        
        Args:
            text: The input text to encode.
            
        Returns:
            A list of integer token IDs representing the encoded text.
        """
        tokens = []

        # Sort special tokens by length (longest first) to avoid partial matches
        sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(map(re.escape, sorted_special_tokens))
        if pattern:
            parts = re.split(f"({pattern})", text)
        else:
            parts = [text]

        for part in parts:
            if part in self.special_tokens:
                # If it's a special token, add its ID directly
                tokens.append(self.byte_to_token_id[part.encode("utf-8")])
            else:
                # Otherwise, tokenize normally using BPE
                tokens.extend(self._tokenize_normal(part))

        return tokens

    def encode_iterable(self, iterable: Iterable[str]) -> iter:
        """
        Given an iterable of strings (e.g., a file handle), yield token IDs lazily.
        
        Args:
            iterable: An iterable source of text chunks.
            
        Yields:
            Token IDs generated by processing the input iterable.
        """
        for chunk in iterable:
            yield from self.encode(chunk)


    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs back into a human-readable string.
        
        Args:
            ids: A list of integer token IDs.
            
        Returns:
            The decoded string representation of the input token IDs.
        """
        # Concatenate all token bytes
        full_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        
        # Decode bytes to string, replacing invalid sequences
        return full_bytes.decode("utf-8", errors="replace")

    def _tokenize_normal(self, text: str) -> list[int]:
        """
        Tokenize a normal piece of text (not a special token) into token IDs.
        
        Args:
            text: A string to tokenize.
            
        Returns:
            A list of token IDs representing the tokenized text.
        """
        # Pre-tokenization
        pre_tokens = []
        for m in re.finditer(PAT, text):
            word = m.group(0)
            pre_tokens.append(word)

        token_ids = []
        for token in pre_tokens:
            # Convert token to bytes tuple
            byte_tuple = to_bytes_tuple(token)
            
            # Apply BPE merges
            merged = self._apply_merges(byte_tuple)
            
            # Get token IDs
            token_ids.extend(self.byte_to_token_id[b] for b in merged)
        
        return token_ids

    def _apply_merges(self, byte_tuple: tuple[bytes, ...]) -> list[bytes]:
        """
        Apply BPE merges to a sequence of bytes.
        
        Args:
            byte_tuple: A tuple of single-byte tokens.
            
        Returns:
            A list of merged byte tokens after applying all applicable merges.
        """
        word: list[bytes] = list(byte_tuple)

        def get_pairs(word: list[bytes]):
            pairs = set()
            prev_char = word[0]
            for char in word[1:]:
                pairs.add((prev_char, char))
                prev_char = char
            return pairs
        
        pairs = get_pairs(word)

        if not pairs:
            return word

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                else:
                    new_word.extend(word[i:j])
                    i = j

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)

        return word


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    # Step 1: Initialize Vocabulary
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256

    special_token_bytes = [token.encode("utf-8") for token in special_tokens]
    for token_bytes in special_token_bytes:
        if token_bytes not in vocab.values():
            vocab[next_id] = token_bytes
            next_id += 1

    # Step 2: Pre-tokenization
    pre_tokens_cnt = defaultdict(int)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    chunks = re.split("|".join(map(re.escape, special_tokens)), text)
    
    for chunk in chunks:
        for m in re.finditer(PAT, chunk):
            word = m.group(0)
            pre_tokens_cnt[to_bytes_tuple(word)] += 1   # key of pre_tokens_cnt e.g. (b'H', b'e', b'l', b'l', b'o')

    # Step 3: Compute BPE Merges
    merges = []

    while len(vocab) < vocab_size:
        pair_counts = defaultdict(int)

        # Count all adjacent byte pairs
        for token, cnt in pre_tokens_cnt.items():
            for i in range(len(token) - 1):
                pair = (token[i], token[i + 1])
                pair_counts[pair] += cnt

        if not pair_counts:
            break  # No more pairs to merge

        # Find the most frequent pair(s)
        max_count = max(pair_counts.values())
        candidates = [k for k, v in pair_counts.items() if v == max_count]
        best_pair = max(candidates)

        a, b = best_pair

        # Create new token
        new_token = a + b
        vocab[next_id] = new_token
        next_id += 1

        # Apply the merge to all pre-tokenized sequences
        # Collect changes to avoid modifying dict during iteration
        changes = []
        for old_pre_token, cnt in pre_tokens_cnt.items():
            # Find all occurrences of the `best_pair` in `token`
            indices = [i for i in range(len(old_pre_token) - 1) if old_pre_token[i:i + 2] == best_pair]
            if indices:
                # Replace each occurrence with `new_token`
                new_pre_token = []
                i = 0
                while i < len(old_pre_token):
                    if i in indices:
                        new_pre_token.append(new_token)
                        i += 2
                    else:
                        new_pre_token.append(old_pre_token[i])
                        i += 1
                new_pre_token = tuple(new_pre_token)
                changes.append((old_pre_token, new_pre_token, cnt))

        # Apply all changes
        for old_pre_token, new_pre_token, cnt in changes:
            pre_tokens_cnt[new_pre_token] = pre_tokens_cnt.get(new_pre_token, 0) + cnt
            del pre_tokens_cnt[old_pre_token]

        # Record the merge
        merges.append((a, b))

    return vocab, merges




from concurrent.futures import ProcessPoolExecutor, as_completed

EOT = "<|endoftext|>"

def _to_bytes_tuple(s: str) -> tuple[bytes, ...]:
    b = s.encode("utf-8")
    return tuple(bytes([x]) for x in b)

def _pretokenize_batch_worker(
    docs: List[str],
    pattern_str: str,
) -> Counter:
    """子进程：对一批文档做预分词并统计（不含 EOT）。"""
    pat = re.compile(pattern_str)
    out = Counter()
    for doc in docs:
        if not doc:
            continue
        for m in pat.finditer(doc):
            seg = m.group(0)
            if seg:
                out[_to_bytes_tuple(seg)] += 1
    return out


def _pretokenize_parallel(
    text: str,
    pattern_str: str,
    n_workers: int | None = None,
    batch_docs: int = 512,
) -> tuple[Dict[tuple[bytes, ...], int], int]:
    """
    先按 <|endoftext|> 切文档；文档内部并行预分词。
    返回：pre_tokens_cnt, eot_count
    """
    parts = text.split(EOT)
    # EOT 出现的次数 = 文档边界数
    eot_count = max(len(parts) - 1, 0)

    # 只对文档内容并行预分词（EOT 自身不进合并）
    docs = [p for p in parts if p]  # 丢弃空串
    if not docs:
        return {}, eot_count

    if n_workers is None or n_workers <= 1:
        # 单进程
        cnt = Counter()
        for i in range(0, len(docs), batch_docs):
            cnt.update(_pretokenize_batch_worker(docs[i:i + batch_docs], pattern_str))
        return dict(cnt), eot_count

    # 多进程
    futures = []
    cnt = Counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i in range(0, len(docs), batch_docs):
            batch = docs[i:i + batch_docs]
            futures.append(ex.submit(_pretokenize_batch_worker, batch, pattern_str))
        for fut in as_completed(futures):
            cnt.update(fut.result())
    return dict(cnt), eot_count

def run_train_bpe_parallel(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    pattern: str = PAT,
    n_workers: int | None = None,      # 并行度（默认 os.cpu_count()）
    batch_docs: int = 512,             # 每个子任务的文档批大小
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer faster with parallel pre-tokenization.

    - 文档按 <|endoftext|> 切分；EOT 作为原子特殊符号，仅计数，不参与合并。
    - 合并只在每个预分片（来自文档内部）中进行，绝不会跨文档/EOT。
    """

    # -----------------------------
    # Step 0: read corpus
    # -----------------------------
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # -----------------------------
    # Step 1: initialize vocabulary
    # -----------------------------
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    byte_to_id: Dict[bytes, int] = {v: k for k, v in vocab.items()}
    next_id = 256

    # 先把 EOT 放进 special_tokens（若未包含）
    if EOT not in special_tokens:
        special_tokens = special_tokens + [EOT]

    # 插入特殊符号（UTF-8）
    unique_special_bytes: List[bytes] = []
    for s in special_tokens:
        b = s.encode("utf-8")
        if b not in byte_to_id:
            unique_special_bytes.append(b)
    min_needed = 256 + len(unique_special_bytes)
    if vocab_size < min_needed:
        raise ValueError(
            f"vocab_size={vocab_size} too small; need >= {min_needed} "
            f"(256 bytes + {len(unique_special_bytes)} specials)"
        )
    for b in unique_special_bytes:
        vocab[next_id] = b
        byte_to_id[b] = next_id
        next_id += 1

    eot_bytes = EOT.encode("utf-8")

    # -----------------------------
    # Step 2: pre-tokenization (parallel)
    # -----------------------------
    pre_tokens_cnt_dict, eot_count = _pretokenize_parallel(
        text=text,
        pattern_str=pattern,
        n_workers=(os.cpu_count() if n_workers is None else n_workers),
        batch_docs=batch_docs,
    )
    pre_tokens_cnt: Dict[tuple[bytes, ...], int] = defaultdict(int, pre_tokens_cnt_dict)

    # 把 EOT 作为原子预分片计数（不参与 pair 统计，因为长度为 1）
    if eot_count > 0:
        pre_tokens_cnt[(eot_bytes,)] += eot_count

    # -----------------------------
    # Step 3: BPE training loop
    # -----------------------------
    merges: List[Tuple[bytes, bytes]] = []

    def choose_best_pair(pair_counts: Dict[Tuple[bytes, bytes], int]) -> Tuple[bytes, bytes] | None:
        if not pair_counts:
            return None
        # 确定性 tie-break：先比频次，再比字典序
        return max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    while len(vocab) < vocab_size:
        # 统计相邻 pair（只会在文档内部/预分片内部）
        pair_counts: Dict[Tuple[bytes, bytes], int] = defaultdict(int)
        for token_tuple, cnt in pre_tokens_cnt.items():
            if len(token_tuple) < 2:
                continue
            t = token_tuple
            for i in range(len(t) - 1):
                pair_counts[(t[i], t[i + 1])] += cnt

        best_pair = choose_best_pair(pair_counts)
        if best_pair is None:
            break

        a, b = best_pair
        new_token = a + b

        # 若该字节串已存在，则复用 id；否则新增
        if new_token in byte_to_id:
            new_id = byte_to_id[new_token]
        else:
            new_id = next_id
            vocab[new_id] = new_token
            byte_to_id[new_token] = new_id
            next_id += 1

        # 应用合并（线性扫描，非重叠替换）
        changes = []
        for old_tuple, cnt in list(pre_tokens_cnt.items()):
            if len(old_tuple) < 2:
                continue
            i = 0
            changed = False
            out: List[bytes] = []
            while i < len(old_tuple):
                if i + 1 < len(old_tuple) and old_tuple[i] == a and old_tuple[i + 1] == b:
                    out.append(new_token)
                    i += 2
                    changed = True
                else:
                    out.append(old_tuple[i])
                    i += 1
            if changed:
                changes.append((old_tuple, tuple(out), cnt))

        if not changes:
            break

        # 累加更新（防御式写法，避免未来策略调整时覆盖）
        for old_tuple, new_tuple, cnt in changes:
            pre_tokens_cnt[new_tuple] = pre_tokens_cnt.get(new_tuple, 0) + cnt
            del pre_tokens_cnt[old_tuple]

        merges.append((a, b))

    return vocab, merges