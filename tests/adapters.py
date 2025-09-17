from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO, Iterator, Optional, Callable

import numpy
import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from pydantic import typing
from torch import Tensor, nn

from einops import rearrange, einsum
import einx


class Linear(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))

        std = (2 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(self.W, mean=0., std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(
            self.W, x,
            "out_features in_features, ... in_features -> ... out_features"
        )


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

    linear_layer = Linear(d_in, d_out, device=in_features.device)
    state_dict = {"W": weights}

    linear_layer.load_state_dict(state_dict)

    return linear_layer(in_features)



class Embedding(nn.Module):
    def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.W = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.W, mean=0., std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.W[token_ids]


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

    state_dict = {"W": weights}
    embedding = Embedding(vocab_size, d_model, device=token_ids.device)
    embedding.load_state_dict(state_dict)

    return embedding(token_ids)


class SwiGLU(nn.Module):
    def __init__(
            self,
            in_features: int,
            middle_features: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(middle_features, in_features, device=device, dtype=dtype))
        self.W3 = nn.Parameter(torch.empty(middle_features, in_features, device=device, dtype=dtype))
        self.W2 = nn.Parameter(torch.empty(in_features, middle_features, device=device, dtype=dtype))

        std = (2 / (in_features + middle_features)) ** 0.5
        nn.init.trunc_normal_(self.W1, mean=0., std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.W2, mean=0., std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.W3, mean=0., std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # W2(SiLU(W1 x) ⊙ W3 x)
        W1_x = einsum(
            self.W1, x,
            "d_ff d_model, ... d_model -> ... d_ff"
        )

        W3_x = einsum(
            self.W3, x,
            "d_ff d_model, ... d_model -> ... d_ff"
        )

        silu = torch.sigmoid(W1_x) * W1_x

        return einsum(
            self.W2, silu * W3_x,
            "d_model d_ff, ... d_ff -> ... d_model"
        )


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
    position_wise_layer = SwiGLU(d_model, d_ff, device=in_features.device)
    state_dict = {"W1": w1_weight, "W2": w2_weight, "W3": w3_weight}
    position_wise_layer.load_state_dict(state_dict)

    return position_wise_layer(in_features)


def scaled_dot_product_attention(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor | None = None,
):
    d = keys.size(-1)

    scores = einsum(
        queries, keys,
        "... queries d_k, ... keys d_k -> ... queries keys"
    )

    scores = scores / math.sqrt(d)

    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))

    softmax_ = softmax(scores, dim=-1)
    return einsum(
        softmax_, values,
        "... queries keys, ... keys d_v -> ... queries d_v"
    )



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
    return scaled_dot_product_attention(Q, K, V, mask=mask)


class MultiheadSelfAttention(nn.Module):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            with_rope: bool = True,
            theta: float = 1.0,
            max_seq_len: int = 512,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        # d_k = d_v = d_model / h
        d = int(d_model / num_heads)
        assert d * num_heads == d_model, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.with_rope = with_rope

        self.WQ = nn.Parameter(torch.empty(num_heads*d, d_model, device=device, dtype=dtype))
        self.WK = nn.Parameter(torch.empty(num_heads*d, d_model, device=device, dtype=dtype))
        self.WV = nn.Parameter(torch.empty(num_heads*d, d_model, device=device, dtype=dtype))
        self.WO = nn.Parameter(torch.empty(d_model, num_heads*d, device=device, dtype=dtype))

        std = math.sqrt(2.0 / (d * num_heads + d_model))

        nn.init.trunc_normal_(self.WQ, mean=0., std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.WK, mean=0., std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.WV, mean=0., std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.WO, mean=0., std=std, a=-3*std, b=3*std)

        self.rope_layer: RotaryPositionalEmbedding | None = None

        if with_rope:
            self.rope_layer = RotaryPositionalEmbedding(theta=theta, d_k=d, max_seq_len=max_seq_len, device=device)


    def forward(self, x: torch.Tensor, token_positions=None) -> torch.Tensor:
        # 1. 线性映射 x: (batch_size, ..., seq_len, d_model)  W: (3, h*d, d_model)
        linear_results = einx.dot(
            "n (h d) d_model, ... seq_len d_model -> n ... h seq_len d",
            torch.stack([self.WQ, self.WK, self.WV], dim=0), x,
            h = self.num_heads,
        )

        Q, K, V = linear_results  # (batch_size, ..., h, seq_len, d)

        # 2. RoPE
        if self.with_rope:
            seq_len = x.size(-2)
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

            Q = self.rope_layer(Q, token_positions)
            K = self.rope_layer(K, token_positions)

        # 3. 因果掩码
        query_len = Q.size(-2)
        key_len = K.size(-2)

        mask = torch.tril(torch.ones(query_len, key_len, device=x.device, dtype=torch.bool), diagonal=0)

        # 4. 注意力机制
        multihead = scaled_dot_product_attention(queries=Q, keys=K, values=V, mask=mask)

        # 5. Multi Head Self Attention
        out = einx.dot(
            "d_model (h d_v), ... h query_len d_v -> ... query_len d_model",
            self.WO, multihead,
            h = self.num_heads,
        )
        return out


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
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    multihead_attention_layer = MultiheadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
        with_rope=False,
        device=in_features.device,
        dtype=in_features.dtype,
    )

    print(f"d_k: {q_proj_weight.size(-2)}")
    print(f"f_in: {q_proj_weight.size(-1)}")

    state_dict = {
        "WQ": q_proj_weight,
        "WK": k_proj_weight,
        "WV": v_proj_weight,
        "WO": o_proj_weight,
    }
    multihead_attention_layer.load_state_dict(state_dict)

    return multihead_attention_layer(in_features)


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
    multihead_attention_layer = MultiheadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
        with_rope=True,
        theta=theta,
        max_seq_len=max_seq_len,
        device=in_features.device,
        dtype=in_features.dtype,
    )

    state_dict = {
        "WQ": q_proj_weight,
        "WK": k_proj_weight,
        "WV": v_proj_weight,
        "WO": o_proj_weight,
    }
    multihead_attention_layer.load_state_dict(state_dict)

    return multihead_attention_layer(in_features, token_positions)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
            self,
            theta: float,
            d_k: int,
            max_seq_len: int,
            device: torch.device | None = None
    ):
        super().__init__()

        assert d_k % 2 == 0, "d_k must be even"

        d = int(d_k / 2)

        # 构造 i 和 k 的网络
        i = rearrange(torch.arange(max_seq_len), 'n -> n 1')
        k = rearrange(torch.arange(d), 'd -> 1 d')

        # 定义 angle，形状为 (max_seq_len, d_k/2)
        angle = i / theta ** (2 * k / d_k)

        # 计算 cos 和 sin
        cos_theta = torch.cos(angle).to(device)
        sin_theta = torch.sin(angle).to(device)


        self.register_buffer("cos_theta", cos_theta, persistent=False)
        self.register_buffer("sin_theta", sin_theta, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_theta[token_positions]
        sin = self.sin_theta[token_positions]

        x_even = x[..., ::2]
        x_odd = x[..., 1::2]

        x_rot_even = cos * x_even - sin * x_odd
        x_rot_odd = sin * x_even + cos * x_odd

        return rearrange(
            torch.stack([x_rot_even, x_rot_odd], dim=-1),
            '... d two -> ... (d two)'
        )


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    RoPE = RotaryPositionalEmbedding(theta, d_k, max_seq_len)
    return RoPE(in_query_or_key, token_positions)


class TransformerBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            eps: float = 1e-5,
            theta: float = 1.0,
            max_seq_len: int = 512,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.rmsnorm_layer1 = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )
        self.rmsnorm_layer2 = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )
        self.multihead_attention_layer = MultiheadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            with_rope=True,
            theta=theta,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype
        )
        self.feedforward_layer = SwiGLU(
            in_features=d_model,
            middle_features=d_ff,
            device=device,
            dtype=dtype
        )

    def forward(self, x: torch.Tensor, token_positions: Int[Tensor, " ... sequence_length"] | None = None):
        # The first sub-layer
        y = x + self.multihead_attention_layer(self.rmsnorm_layer1(x), token_positions)

        # The second sub-layer
        y = y + self.feedforward_layer(self.rmsnorm_layer2(y))

        return y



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
    transformer_block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        theta=theta,
        max_seq_len=max_seq_len,
        device=in_features.device,
        dtype=in_features.dtype,
    )

    multihead_attention_layer_dict = {
        "WQ": weights["attn.q_proj.weight"],
        "WK": weights["attn.k_proj.weight"],
        "WV": weights["attn.v_proj.weight"],
        "WO": weights["attn.output_proj.weight"],
    }
    rmsnorm_layer1_dict = {
        "gamma": weights["ln1.weight"],
    }
    rmsnorm_layer2_dict = {
        "gamma": weights["ln2.weight"],
    }
    feedforward_layer_dict = {
        "W1": weights["ffn.w1.weight"],
        "W2": weights["ffn.w2.weight"],
        "W3": weights["ffn.w3.weight"],
    }

    transformer_block.multihead_attention_layer.load_state_dict(multihead_attention_layer_dict)
    transformer_block.rmsnorm_layer1.load_state_dict(rmsnorm_layer1_dict)
    transformer_block.rmsnorm_layer2.load_state_dict(rmsnorm_layer2_dict)
    transformer_block.feedforward_layer.load_state_dict(feedforward_layer_dict)

    return transformer_block(in_features)


class TransformerLM(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            context_length: int,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            rope_theta: float,
            eps: float = 1e-5,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        # Token Embedding
        self.token_embeddings = Embedding(
            num_embeddings=vocab_size,
            embedding_dim = d_model,
            device=device,
            dtype=dtype,
        )

        # Transformer Blocks
        layers = []
        for _ in range(num_layers):
            layers.append(
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    theta=rope_theta,
                    max_seq_len=context_length,
                    device=device,
                    dtype=dtype,
                    eps=eps,
                )
            )

        self.layers = nn.ModuleList(layers)

        # Final layer norm and lm head
        self.ln_final = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype,
        )
        self.lm_head = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype,
        )

    def forward(
            self,
            token_ids: Int[Tensor, " ... sequence_length"],
            token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, " ... sequence_length vocab_size"]:
        # token embeddings
        x = self.token_embeddings(token_ids)

        # prepare token_positions
        seq_len = x.size(-2)
        if token_positions is None:
            token_positions=  torch.arange(seq_len, device=x.device, dtype=torch.long)

        # Transformer Blocks
        for block in self.layers:
            x = block(x, token_positions=token_positions)

        # Final RMSNorm and lm head
        x = self.ln_final(x)
        logits = self.lm_head(x)

        return logits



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
    """Given the weights of a Transformer language model and input indices,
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
    device = in_indices.device
    dtype = in_indices.dtype
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
        device=device,
    )
    state_dict = {}
    state_dict["token_embeddings.W"] = weights["token_embeddings.weight"]
    state_dict["ln_final.gamma"] = weights["ln_final.weight"]
    state_dict["lm_head.W"] = weights["lm_head.weight"]

    for i in range(num_layers):
        src_prefix = f"layers.{i}"
        dst_prefix = f"layers.{i}"

        state_dict[f"{dst_prefix}.multihead_attention_layer.WQ"] = weights[f"{src_prefix}.attn.q_proj.weight"]
        state_dict[f"{dst_prefix}.multihead_attention_layer.WK"] = weights[f"{src_prefix}.attn.k_proj.weight"]
        state_dict[f"{dst_prefix}.multihead_attention_layer.WV"] = weights[f"{src_prefix}.attn.v_proj.weight"]
        state_dict[f"{dst_prefix}.multihead_attention_layer.WO"] = weights[f"{src_prefix}.attn.output_proj.weight"]

        state_dict[f"{dst_prefix}.rmsnorm_layer1.gamma"] = weights[f"{src_prefix}.ln1.weight"]
        state_dict[f"{dst_prefix}.rmsnorm_layer2.gamma"] = weights[f"{src_prefix}.ln2.weight"]
        state_dict[f"{dst_prefix}.feedforward_layer.W1"] = weights[f"{src_prefix}.ffn.w1.weight"]
        state_dict[f"{dst_prefix}.feedforward_layer.W2"] = weights[f"{src_prefix}.ffn.w2.weight"]
        state_dict[f"{dst_prefix}.feedforward_layer.W3"] = weights[f"{src_prefix}.ffn.w3.weight"]

    model.load_state_dict(state_dict)

    logits = model(in_indices)
    return logits



class RMSNorm(nn.Module):
    def __init__(
            self,
            d_model: int,
            eps: float = 1e-5,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.eps = eps  ## 超参数，不可学习
        self.gamma = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        result = torch.div(x * self.gamma, rms)

        return result.to(in_dtype)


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
    rms_layer = RMSNorm(d_model, eps, device=in_features.device)
    state_dict = {"gamma": weights}
    rms_layer.load_state_dict(state_dict)

    return rms_layer(in_features)



def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    raise NotImplementedError


def get_batch(
        x: npt.NDArray,
        batch_size: int,
        context_length: int,
        device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    starts = numpy.random.randint(low=0, high=len(x)-context_length, size=batch_size)

    out1, out2 = [], []

    for start in starts:
        out1.append(x[start:start+context_length])
        out2.append(x[start+1:start+1+context_length])

    out = (out1, out2)
    return tuple(map(lambda x: torch.from_numpy(numpy.array(x, dtype=numpy.int64)).long().to(device), out))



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
    return get_batch(dataset, batch_size, context_length, device)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_value = x.max(dim=dim, keepdim=True)[0]
    v = x - max_value
    return torch.exp(v) / torch.sum(torch.exp(v), dim=dim, keepdim=True)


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
    return softmax(in_features, dim)


def cross_entropy(logits, targets):
    # 1. Subtract the largest element for numerical stability.
    max_value = logits.max(dim=-1, keepdim=True)[0]
    logits = logits - max_value

    # 2. Cancel out log and exp whenever possible.
    log_sum_exp = torch.log(torch.sum(torch.exp(logits), dim=-1, keepdim=False))
    pred = torch.gather(logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = log_sum_exp - pred

    # 3. Handle any additional batch dimensions and return the average across the batch.
    return torch.mean(loss)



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
    return cross_entropy(inputs, targets)

def gradient_clipping(
        params: Iterable[torch.nn.Parameter],
        max_l2_norm: float,
        eps: float = 1e-6,
):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return

    total_norm = torch.norm(torch.stack([g.detach().norm(2) for g in grads]), 2)

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)




def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """


    gradient_clipping(parameters, max_l2_norm)


class AdamW(torch.optim.Optimizer):
    def __init__(self,
                 params,
                 lr=1e-3,
                 betas=(0.9, 0.999),
                 eps=1e-8,
                 weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data

                # 获取超参数
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                weight_decay = group["weight_decay"]

                # 获取参数的 state
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data)
                    state["exp_avg_sq"] = torch.zeros_like(p.data)
                state["step"] += 1

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                t = state["step"]

                # 原地操作，更新一阶/二阶张量
                exp_avg.mul_(beta1).add_(grad, alpha=1-beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1-beta2)

                # 偏差修正
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                # Adam update
                denom = exp_avg_sq.sqrt().add_(eps)
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

                # 解耦权重衰减
                if weight_decay != 0:
                    p.data.mul_(1-lr*weight_decay)
        return loss



def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    return AdamW


def lr_cosine_schedule(t, max_lr, min_lr, warmup_iters, cycle_iters):
    # Warm-up
    if t < warmup_iters:
        return max_lr * (t / warmup_iters)

    # Cosine annealing
    elif warmup_iters <= t <= cycle_iters:
        return min_lr + 0.5 * (1 + math.cos(math.pi * (t - warmup_iters)/(cycle_iters - warmup_iters))) * (max_lr - min_lr)

    elif t > cycle_iters:
        return min_lr

    else:
        return None


import argparse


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
    return lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)


def save_checkpoint(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        iteration: int,
        out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
        args: argparse.Namespace | None = None
):
    if args is not None:
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "args": vars(args)
        }
    else:
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration
        }

    torch.save(state, out)


def load_checkpoint(
        src: str | os.PathLike | BinaryIO | IO[bytes],
        model: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
):
    state = torch.load(src)
    if model is not None:
        model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])

    iteration = state["iteration"]

    try:
        args = argparse.Namespace(**state["args"])
    except KeyError:
        pass

    try:
        return iteration, args
    except Exception:
        return iteration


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
    save_checkpoint(model, optimizer, iteration, out)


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
    try:
        iteration, _ = load_checkpoint(src, model, optimizer)
    except Exception:
        iteration = load_checkpoint(src, model, optimizer)
    return iteration



def generate_next_token_id(
        model: torch.nn.Module,
        token_list: list,
        temperature: float,
        threshold: float,
        device: torch.device | None = None
):
    model.eval()
    tokens = torch.tensor(token_list, dtype=torch.long)
    tokens = tokens.to(device)

    next_token_logits = model(tokens)[-1]

    # Temperature scaling
    next_token_logits /= temperature
    probs = softmax(next_token_logits, dim=-1)

    # top-p sampling
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)

    mask = cum <= threshold
    mask[..., 0] = True

    filtered_probs = sorted_probs * mask
    filtered_probs /= torch.sum(filtered_probs, dim=-1)

    # 采样
    next_token_id = sorted_idx.gather(-1, torch.multinomial(filtered_probs, 1))

    return next_token_id.item()



def generate(
        model: torch.nn.Module,
        tokenizer: Tokenizer,
        prompt: str,
        temperature: float,
        threshold: float,
        max_num: int | None = None,
        max_length: int = 512,
        device: torch.device | None = None
):
    # 将 prompt 转换为 token_list
    token_list = tokenizer.encode(prompt)

    start = len(token_list)

    # 根据输入判断生成模式
    if max_num is not None:
        for i in range(max_num):
            next_token_id = generate_next_token_id(model, token_list, temperature, threshold, device)
            token_list.append(next_token_id)

    else:
        end_token_id = tokenizer.encode("<|endoftext|>")[0]
        next_token_id = -1

        while next_token_id != end_token_id and len(token_list) < max_length:
            next_token_id = generate_next_token_id(model, token_list, temperature, threshold)
            token_list.append(next_token_id)

    out = tokenizer.decode(token_list[start:])

    return out



import re


class Tokenizer:
    def __init__(self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []

        # 预先构建字典，加快查询速度
        self.token2id = {v: k for k, v in vocab.items()}
        self.merges_dict = {merge_pair: i for i, merge_pair in enumerate(merges)}
        self.special_token_str_set = set(self.special_tokens)
        self.special_token_set = set([t.encode("utf-8") for t in self.special_tokens])


    @classmethod
    def from_files(cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ):
        vocab = load_vocab(vocab_filepath)
        merges = load_merges(merges_filepath)
        return cls(vocab, merges, special_tokens)


    def _find_best_merge(self, tokens: list[bytes]) -> tuple[tuple[bytes, bytes] | None, int | float]:
        """
        在给定 token 序列中，找到 rank 最小的可合并 pair。
        返回 (pair, rank)，若不存在可合并 pair，则返回 (None, \infty)。
        """
        candidates = []
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in self.merges_dict:
                candidates.append((pair, self.merges_dict[pair]))

        if candidates:
            return min(candidates, key=lambda x: x[1])
        else:
            return None, float("inf")


    def encode(self, text: str) -> list[int]:
        # 1. pre-tokenize
        pre_token_re = re.compile(PAT)

        # 对 special tokens 进行长度排序，避免长 token 被截断
        special_tokens = self.special_tokens
        special_tokens = sorted(special_tokens, key=len, reverse=True)

        special_pat = "|".join(re.escape(t) for t in special_tokens)

        special_token_re = re.compile(f"({special_pat})") if special_pat != "" else None  # 此处需要捕获特殊 token

        # 统一换行符
        text = re.sub(r"\r\n?|\n", "\n", text)

        # 按特殊 token 分割文本
        if special_token_re:
            parts = special_token_re.split(text)
        else:
            parts = [text]

        pre_tokens: list[bytes] = []

        for part in parts:
            if not part:
                continue

            # 特殊 token 不做分词处理，直接加入到列表中
            if part in self.special_token_str_set:
                pre_tokens.append(part.encode("utf-8"))
                continue

            # 正常分词
            for pre_token_str in pre_token_re.finditer(part):
                pre_token_str = pre_token_str.group()
                pre_token = pre_token_str.encode("utf-8")
                pre_tokens.append(pre_token)


        # 2. Apply the merges
        merges_dict = self.merges_dict
        tokens: list[bytes] = []

        for pre_token in pre_tokens:
            # 如果为特殊 token，跳过合并过程
            if pre_token in self.special_token_set:
                tokens.append(pre_token)
                continue

            old_pre_token: list[bytes] = [bytes([b]) for b in pre_token]

            new_pre_token = []

            # 合并
            while True:
                merge_pair, rank = self._find_best_merge(old_pre_token)
                if not merge_pair:
                    break

                new_pre_token = []
                i = 0
                while i < len(old_pre_token):
                    if i < len(old_pre_token) - 1 and (old_pre_token[i], old_pre_token[i + 1]) == merge_pair:
                        new_pre_token.append(old_pre_token[i] + old_pre_token[i + 1])
                        i += 2
                    else:
                        new_pre_token.append(old_pre_token[i])
                        i += 1

                old_pre_token = new_pre_token

            if len(new_pre_token) != 0:
                # 将分割后的字节添加进列表中
                tokens.extend(new_pre_token)
            else:
                tokens.extend(old_pre_token)


        # 3. 将得到的 token 序列转换为 ID 序列
        token2id = self.token2id
        encoded_text: list[int] = []

        for token in tokens:
            tk_id = token2id[token]
            encoded_text.append(tk_id)

        return encoded_text

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id
            # yield self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        text_list: list[bytes] = []
        for i in ids:
            text_list.append(self.vocab[i])
        text = b"".join(text_list)

        # 得到的字节序列分情况解码
        try:
            return text.decode("utf-8")
        except UnicodeDecodeError:
            return text.decode("latin-1")

import statistics

def main2():
    test_path = r"D:\data\projects\assignment1-basics\data\TinyStories\TinyStories-valid.txt"

    tinystories = r"D:\data\projects\assignment1-basics\data\TinyStories\TinyStories-valid.txt"
    owt = r"D:\data\projects\assignment1-basics\data\owt-sample\owt_valid.txt\owt_valid.txt"

    vocab1 = r"D:\data\projects\assignment1-basics\results\vocab\tinystories_vocab.json"
    merges1 = r"D:\data\projects\assignment1-basics\results\merges\tinystories_merges.json"

    vocab2 = r"D:\data\projects\assignment1-basics\results\vocab\owt_vocab.json"
    merges2 = r"D:\data\projects\assignment1-basics\results\merges\owt_merges.json"

    special_tokens = ["<|endoftext|>"]

    tokenizer1 = Tokenizer.from_files(vocab1, merges1, special_tokens)
    tokenizer2 = Tokenizer.from_files(vocab2, merges2, special_tokens)

    file_paths = [tinystories, owt]

    encoded_text_path = r"D:\data\projects\assignment1-basics\results\token_ids.bin"

    for file_path in file_paths:
        with open(file_path, "rb") as f:
            if file_path == tinystories:
                file_name = "TinyStories"
                tokenizer = tokenizer1
            else:
                file_name = "OpenWebText"
                tokenizer = tokenizer2

            num_chunks = 28
            boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

            def iter_chunks(f, boundaries):
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    f.seek(start)
                    yield f.read(end - start).decode("utf-8", errors="ignore")

            with open(encoded_text_path, "wb") as out_f:
                for id_ in tokenizer.encode_iterable(iter_chunks(f, boundaries)):
                    out_f.write(id_.to_bytes(2, "little"))
                    


    #
    # file_paths = [tinystories, owt]
    #
    # for file_path in file_paths:
    #
    #
    #     with (open(file_path, "rb") as f):
    #         if file_path == tinystories:
    #             file_name = "TinyStories"
    #         else:
    #             file_name = "OpenWebText"
    #
    #         num_chunks = 28
    #         boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")
    #
    #         start, end = list(zip(boundaries[:-1], boundaries[1:]))[0]
    #
    #         f.seek(start)
    #         chunk = f.read(end - start).decode("utf-8", errors="ignore")
    #         chunk = re.sub(r"\r\n?|\n", "\n", chunk)
    #
    #         split_re = re.compile(r"<|endoftext|>")
    #         docs = split_re.split(chunk)
    #
    #         i = 0
    #         for doc in docs:
    #             if i == 10:
    #                 break
    #
    #             compression_ratio_list_1 = []
    #             compression_ratio_list_2 = []
    #
    #             ids1 = tokenizer1.encode(doc)
    #
    #             if len(ids1) > 1:
    #                 i += 1
    #
    #                 print(f"这是第 {i} 篇文章：")
    #
    #                 ids2 = tokenizer2.encode(doc)
    #
    #                 compression_ratio_list_1.append(len(doc.encode("utf-8")) / len(ids1))
    #                 compression_ratio_list_2.append(len(doc.encode("utf-8")) / len(ids2))
    #
    #                 print(ids1)
    #                 print(ids2)
    #                 print("\n")
    #
    #         print(f"TinyStories 上训练得到的 Tokenizer 在 {file_name} 数据集上的平均压缩率为： {statistics.mean(compression_ratio_list_1)}")
    #         print(f"OpenWebText 上训练得到的 Tokenizer 在 {file_name} 数据集上的平均压缩率为： {statistics.mean(compression_ratio_list_2)}")

    # bytes = 0
    #
    # start = time.time()
    # for i in range(3):
    #     with open(tinystories, "rb") as f:
    #         num_chunks = 28
    #         boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")
    #
    #         for start, end in zip(boundaries[:-1], boundaries[1:]):
    #             f.seek(start)
    #             chunk = f.read(end - start).decode("utf-8", errors="ignore")
    #
    #             tokenizer1.encode(chunk)
    #
    #             bytes += len(chunk.encode("utf-8"))
    # end = time.time()
    # throughput_rate = bytes / (end - start)
    # print(f"平均吞吐量为 {throughput_rate} bytes/s")
    # print(f"对 Pile dataset 进行编码（825GB文本）需要花费 {(825 * 1024 * 1024 * 1024 / throughput_rate) / (3600 * 24 * 365)} 年")



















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

    return Tokenizer(vocab, merges, special_tokens)





from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
import os
from collections import Counter
from tqdm import tqdm

# 全局变量
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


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

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File does not exist: {input_path}")


    # 1. 初始化词库
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    special_tokens_vocab = {256 + i: token.encode("utf-8") for i, token in enumerate(special_tokens)}
    vocab.update(special_tokens_vocab)

    #  regex-based pre-tokenizer
    pre_token_re = re.compile(PAT)

    special_pat = "|".join(re.escape(t) for t in special_tokens)
    special_token_re = re.compile(special_pat) if special_pat != "" else None

    pre_token_dict: dict[bytes, list] = {}  # 记录 pre_token 的频数和划分方式
    pair_dict: dict[tuple[bytes, bytes], list] = {}  # 记录字节对的频数和位置（位于哪些tokens）
    merges: list[tuple[bytes, bytes]] = []


    # 2. 统计 pre-tokens
    with open(input_path, "rb") as f:
        num_chunks = 28  # 对于 TinyStories 训练集，chunk size 大约为 64MB
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

        for start, end in tqdm(
                zip(boundaries[:-1], boundaries[1:]),
                total=num_chunks,
                unit="chunk",
                desc="正在统计语料库"):

            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # 换行符规范化（易错）
            chunk = re.sub(r"\r\n?|\n", "\n", chunk)

            # 去除特殊字符
            if special_token_re is not None:
                parts = special_token_re.split(chunk)
            else:
                parts = [chunk]

            for part in parts:
                if not part:
                    continue

                # pre-tokenization
                for pre_token_str in pre_token_re.finditer(part):
                    pre_token_str = pre_token_str.group()
                    pre_token = pre_token_str.encode("utf-8")

                    try:
                        pre_token_dict[pre_token][0] += 1
                    except KeyError:
                        split_token = [bytes([b]) for b in pre_token]
                        pre_token_dict[pre_token] = [1, split_token]

                    _, split_token = pre_token_dict[pre_token]
                    for suc_pair in zip(split_token, split_token[1:]):
                        try:
                            pair_dict[suc_pair][0] += 1
                            pair_dict[suc_pair][1].add(pre_token)
                        except KeyError:
                            pair_dict[suc_pair] = [1, {pre_token}]


    # 3. 合并
    def replace_in_split(
            split: list[bytes],
            merge_pair: tuple[bytes, bytes],
            new_tok: bytes,
    ) -> list[bytes]:
        out: list[bytes] = []
        i = 0
        L = len(split)
        while i < L:
            if i + 1 < L and (split[i], split[i + 1]) == merge_pair:
                out.append(new_tok)
                i += 2
            else:
                out.append(split[i])
                i += 1
        return out

    # 合并
    flag = 0
    pbar = tqdm(
        total=vocab_size,
        unit="token",
        desc="正在进行字节对合并")

    while len(vocab) < vocab_size and pair_dict:
        pbar.update(1)

        # 找最大频率的字节对
        max_freq = max(freq for freq, _ in pair_dict.values())

        # 选取最大字典序的字节对
        candidate_pairs = [pair for pair, (freq, _) in pair_dict.items() if freq == max_freq]
        merge_pair = max(candidate_pairs)

        # 生成新 token
        new_token = merge_pair[0] + merge_pair[1]
        merges.append(merge_pair)
        vocab[len(vocab)] = new_token

        # 找出包含 new token 的 pre-tokens
        _, pre_tokens_with_pair = pair_dict.pop(merge_pair)

        for pre_token in list(pre_tokens_with_pair):
            tok_freq, old_split = pre_token_dict[pre_token]

            # 构造新旧划分的相邻字节对序列
            old_adj_pairs = list(zip(old_split, old_split[1:]))
            new_split = replace_in_split(old_split, merge_pair, new_token)
            new_adj_pairs = list(zip(new_split, new_split[1:]))

            # 更新 pre-token 的划分方式
            pre_token_dict[pre_token][1] = new_split

            old_counts = Counter(old_adj_pairs)
            new_counts = Counter(new_adj_pairs)

            # 减去旧计数，加上新计数
            for pair, count in old_counts.items():
                dec = count * tok_freq
                # 更新非合并对的频数和位置
                try:
                    pair_dict[pair][0] -= dec
                    pair_dict[pair][1].discard(pre_token)
                except KeyError:
                    continue

            for pair, count in new_counts.items():
                inc = count * tok_freq
                try:
                    pair_dict[pair][0] += inc
                    pair_dict[pair][1].add(pre_token)
                except KeyError:
                    pair_dict[pair] = [inc, {pre_token}]

    remaining = pbar.total - pbar.n
    if remaining > 0:
        pbar.update(remaining)
    pbar.close()
    print(f"BPE 训练完成！")

    # # 保存 BPE
    # save_bpe(vocab, merges)

    # 保存 vocab 和 merges
    save_vocab(vocab)
    save_merges(merges)

    return vocab, merges


import json


def save_bpe(vocab, merges, save_path="../results/bpe_model.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 序列化
    vocab_serializable = {idx: token.decode("latin-1") for idx, token in vocab.items()}
    merges_serializable = [[a.decode("latin-1"), b.decode("latin-1")] for a, b in merges]

    bpe_model = {
        "vocab": vocab_serializable,
        "merges": merges_serializable,
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(bpe_model, f, ensure_ascii=False, indent=2)

    print(f"[INFO] BPE 模型保存至 {save_path}")


def save_vocab(vocab, save_path="../results/vocab/vocab.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 序列化
    vocab_serializable = {idx: token.decode("latin-1") for idx, token in vocab.items()}

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(vocab_serializable, f, ensure_ascii=False, indent=2)

    print(f"[INFO] vocab file 保存至 {save_path}")


def save_merges(merges, save_path="../results/merges/merges.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 序列化
    merges_serializable = [[a.decode("latin-1"), b.decode("latin-1")] for a, b in merges]

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(merges_serializable, f, ensure_ascii=False, indent=2)

    print(f"[INFO] merges file 保存至 {save_path}")


def load_bpe(load_path="../results/bpe_model.json"):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"BPE model file not found at {load_path}")

    with open(load_path, "r", encoding="utf-8") as f:
        bpe_model = json.load(f)

    vocab = {int(idx): token.encode("latin-1") for idx, token in bpe_model["vocab"].items()}
    merges = [(a.encode("latin-1"), b.encode("latin-1")) for a, b in bpe_model["merges"]]

    return vocab, merges


def load_vocab(load_path="../results/vocab/vocab.json"):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"vocab file not found at {load_path}")

    with open(load_path, "r", encoding="utf-8") as f:
        vocab_serializable = json.load(f)

    vocab = {int(idx): token.encode("latin-1") for idx, token in vocab_serializable.items()}

    return vocab


def load_merges(load_path="../results/merges/merges.json"):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"merges file not found at {load_path}")

    with open(load_path, "r", encoding="utf-8") as f:
        merges_serializable = json.load(f)

    merges = [(a.encode("latin-1"), b.encode("latin-1")) for a, b in merges_serializable]

    return merges



import tracemalloc
import time


def main1():
    tiny_stories_train_path = r"D:\data\projects\assignment1-basics\data\TinyStories\TinyStories-train.txt"
    tiny_stories_valid_path = r"D:\data\projects\assignment1-basics\data\TinyStories\TinyStories-valid.txt"
    owt_valid = r"D:\data\projects\assignment1-basics\data\owt-sample\owt_valid.txt\owt_valid.txt"
    test_path = tiny_stories_valid_path

    # max_vocab_size = 10000
    max_vocab_size = 32000
    special_tokens = ["<|endoftext|>"]

    start = time.time()
    tracemalloc.start()
    run_train_bpe(owt_valid, max_vocab_size, special_tokens)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    end = time.time()

    vocab, merges = load_vocab(), load_merges()

    longest_token = max(vocab.values(), key=len)

    print(f"训练时长：{end - start:.2f} s")
    print(f"峰值内存：{peak / 1024 / 1024:.2f} MB")
    print(f"最长的 token：{longest_token}")


def main3():
    """
    此函数用于获取用于训练的 token IDs
    """
    owt_vocab = "../results/vocab/owt_vocab.json"
    tinystories_vocab = "../results/vocab/tinystories_vocab.json"

    owt_vocab = load_vocab(owt_vocab)
    tinystories_vocab = load_vocab(tinystories_vocab)

    vocab1 = owt_vocab | tinystories_vocab
    vocab2 = {**owt_vocab, **tinystories_vocab}

    print(len(owt_vocab))
    print(len(tinystories_vocab))

    print(f"len(vocab1): {len(vocab1)}")
    print(f"len(vocab2): {len(vocab2)}")



if __name__ == "__main__":
    main3()


