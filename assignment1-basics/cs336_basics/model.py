from collections.abc import Iterable
import math
import os
import typing
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int

from torch import Tensor
from einops import einsum, rearrange

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        Construct a linear transformation module. This function should accept the following parameters:
        in_features: int  final dimension of the input
        out_features: int  final dimension of the output
        device: torch.device | None = None  Device to store the parameters on
        dtype: torch.dtype | None = None  Data type of the parameters
        """
        super().__init__()
        std = math.sqrt(2 / (in_features + out_features))
        self.weight = nn.Parameter(nn.init.trunc_normal_(
            tensor = torch.empty(out_features, in_features, dtype=dtype, device=device),
            mean = 0, std = std, a = -3*std, b = 3*std), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the linear transformation to the input."""
        return einsum(x, self.weight, "... in_features, out_features in_features -> ... out_features")


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        """
        Construct an embedding module. This function should accept the following parameters:
        num_embeddings: int  Size of the vocabulary
        embedding_dim: int  Dimension of the embedding vectors
        device: torch.device | None = None  Device to store the parameters on
        dtype: torch.dtype | None = None  Data type of the parameters
        """
        super().__init__()
        self.weight = nn.Parameter(nn.init.trunc_normal_(
            tensor = torch.empty(num_embeddings, embedding_dim, dtype=dtype, device=device),
            mean = 0, std = 1, a = -3, b = 3), requires_grad=True)

    def forward(self, token_ids: Tensor) -> Tensor:
        """
        Lookup the embedding vectors for the given token IDs
        """
        return self.weight[token_ids, :] # B T -> B T D


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        Construct the RMSNorm module. This function should accept the following parameters:
        d_model: int  Hidden dimension of the model
        eps: float = 1e-5  Epsilon value for numerical stability
        device: torch.device | None = None  Device to store the parameters on
        dtype: torch.dtype | None = None  Data type of the parameters
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, dtype=dtype, device=device),requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model)
        and return a tensor of the same shape.
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        out = x / rms * self.weight
        return out.to(in_dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()

        # round like this?
        self.d_ff = (d_model//24) * 64
        self.w1 = Linear(d_model, self.d_ff)
        self.w2 = Linear(self.d_ff, d_model)
        self.w3 = Linear(d_model, self.d_ff)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2((silu(self.w1(x)) * self.w3(x)))


class SiLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()

        self.d_ff = d_model * 4
        self.w1 = Linear(d_model, self.d_ff)
        self.w2 = Linear(self.d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)))


class RoPE(nn.Module):
    """Applies RoPE to the input tensor"""
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        Construct the RoPE module and create buffers if needed.
        theta: float  Θ value for the RoPE
        d_k: int  dimension of query and key vectors
        max_seq_len: int  Maximum sequence length that will be input
        device: torch.device | None = None  Device to store the buffer on
        """
        super().__init__()
        self.max_seq_len = max_seq_len

        inv_freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2) / d_k))
        positions = torch.arange(max_seq_len)
        freqs = torch.outer(positions, inv_freqs) # seq_len d_pair

        self.register_buffer("sin_buffer", torch.sin(freqs), persistent=False)
        self.register_buffer("cos_buffer", torch.cos(freqs), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        """
        Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        Note that you should tolerate x with an arbitrary number of batch dimensions. You should assume 
        that the token positions are a tensor of shape (..., seq_len) specifying the token positions of 
        x along the sequence dimension
        """
        x_paired = rearrange(x, "... seq_len (d_pair two) -> ... seq_len d_pair two", two = 2)

        sin = self.sin_buffer[token_positions] # ... seq_len d_pair
        cos = self.cos_buffer[token_positions]

        # make rotation matrix, stack them on the last two dimensions
        x1 = x_paired[..., 0]
        x2 = x_paired[..., 1]

        x_rot1 = x1 * cos - x2 * sin
        x_rot2 = x1 * sin + x2 * cos
        rot = torch.stack(
            (x_rot1, x_rot2),
            dim=-1
        ) # ... seq_len d_pair 2

        x_rot = rearrange(rot, "... d_pair two -> ... (d_pair two)", two = 2)
        return x_rot


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        positional_encoder: RoPE | None = None
    ):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        """
        super().__init__()

        assert d_model % num_heads == 0

        d_k = d_model // num_heads
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_k

        self.q_proj= Linear(d_model, d_model)
        self.k_proj= Linear(d_model, d_model)
        self.v_proj= Linear(d_model, d_model)
        self.output_proj= Linear(d_model, d_model)

        self.positional_encoder = positional_encoder

    def forward(
        self,
        x: Float[Tensor, "... seq_len d_model"],
        token_positions: Int[Tensor, "... seq_len"] | None = None
    ):
        seq_len = x.shape[-2]
        
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # rearrange to multiple heads, as a batch
        num_heads = self.num_heads
        Q, K, V = (
            rearrange(
            X,
            "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
            num_heads=num_heads
            )
        for X in (Q, K, V)
        )

        if self.positional_encoder is not None:
            if token_positions is not None:
                # apply to the query and keys
                Q = self.positional_encoder(Q, token_positions)
                K = self.positional_encoder(K, token_positions)

        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        attn_prob = scaled_dot_product_attention(Q, K, V, mask)
        attn_prob = rearrange(
            attn_prob,
            "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)"
        ).contiguous()

        return self.output_proj(attn_prob)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        positional_encoder: RoPE | None = None
    ):
        super().__init__()

        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, positional_encoder)
        self.ln1 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.ln2 = RMSNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        token_positions = torch.arange(x.shape[-2], device=x.device)

        x_attn = self.attn(self.ln1(x), token_positions)
        attn_sublayer_output = x + x_attn
        x_ffn = self.ffn(self.ln2(attn_sublayer_output))
        ffn_sublayer_output = attn_sublayer_output + x_ffn
        return ffn_sublayer_output


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        positional_encoder: RoPE | None = None
    ):
        super().__init__()
        
        self.token_embeddings = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                positional_encoder=positional_encoder
            )
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)


    def forward(
        self,
        x: Float[Tensor, "batch_size sequence_length"]
    ) -> Float[Tensor, "batch_size sequence_length vocab_size"]:

        x = self.token_embeddings(x) # B S D
        for layer in self.layers:
            x = layer(x) # B S D
        
        x = self.ln_final(x) # B S D
        return self.lm_head(x) # B S V


def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


def softmax(x: Tensor, dim: int) -> Tensor:
    x = x - x.amax(dim=dim, keepdim=True)
    prob = torch.exp(x) / torch.exp(x).sum(dim=dim, keepdim=True)
    return prob


def log_softmax(x: Tensor, dim: int) -> Tensor:
    x = x - x.amax(dim=dim, keepdim=True)
    log_prob = x - torch.log(torch.exp(x).sum(dim=dim, keepdim=True))
    return log_prob


def temperature_softmax(x: Tensor, dim: int, tau: float) -> Tensor:
    x = x - x.amax(dim=dim, keepdim=True)
    prob = torch.exp(x/tau) / torch.exp(x/tau).sum(dim=dim, keepdim=True)
    return prob


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Tensor:
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys")
    scores = scores / math.sqrt(d_k)

    # apply mask, where mask value is False, fill with -infinity
    if mask is not None:
        scores.masked_fill_(~mask, float("-inf"))

    attn_prob = softmax(scores, dim=-1)
    return einsum(attn_prob, V, "... queries keys, ... keys d_v -> ... queries d_v")


def cross_entropy(
    inputs: Float[Tensor, "batch_size vocab_size"],
    targets: Int[Tensor, "batch_size"]
    ) -> Float[Tensor, ""]:
    negative_log_softmax_logits = -log_softmax(inputs, -1)
    return torch.mean(torch.gather(negative_log_softmax_logits, -1, targets.unsqueeze(-1)))


def perplexity(loss: Float[Tensor, ""]) -> Float[Tensor, ""]:
    return torch.exp(loss)


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    l2_norm = 0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        g = parameter.grad
        l2_norm += torch.sum(g * g) # sum up all norms

    l2_norm = torch.sqrt(l2_norm)

    if l2_norm >= max_l2_norm:
        for parameter in parameters:
            scale = max_l2_norm / (l2_norm + 1e-6)
            if parameter.grad is None:
                continue
            parameter.grad.mul_(scale)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    """
    Dump all the state from the model, optimizer and iteration into 
    the file-like object out.
    """
    model_state = model.state_dict()
    optim_state = optimizer.state_dict()

    checkpoint = {
        "model": model_state,
        "optimizer": optim_state,
        "iteration": iteration
    }
    torch.save(checkpoint, out)


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer
    ) -> int:
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]