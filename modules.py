"""Reusable neural-network blocks for traffic forecasting.

The module provides:

* temporal multi-head self-attention;
* fixed spatial mixing for I-Trans, UD-Trans, and U-Trans;
* adaptive spatial attention for S-Trans and RI-Trans;
* the shared residual/normalization/FFN scaffold;
* the node-wise forecasting head.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn


def _validate_unit_interval(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}.")
    return value


def _make_ffn(model_dim: int, feed_forward_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(model_dim, feed_forward_dim),
        nn.ReLU(),
        nn.Linear(feed_forward_dim, model_dim),
    )


class MultiHeadSelfAttention(nn.Module):
    """Q/K/V multi-head self-attention."""

    def __init__(self, model_dim: int, num_heads: int) -> None:
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive.")
        if self.num_heads <= 0 or self.model_dim % self.num_heads != 0:
            raise ValueError(
                f"model_dim={self.model_dim} must be divisible by "
                f"num_heads={self.num_heads}."
            )

        self.head_dim = self.model_dim // self.num_heads
        self.FC_Q = nn.Linear(self.model_dim, self.model_dim)
        self.FC_K = nn.Linear(self.model_dim, self.model_dim)
        self.FC_V = nn.Linear(self.model_dim, self.model_dim)
        self.out_proj = nn.Linear(self.model_dim, self.model_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,S,L,D], got shape={tuple(x.shape)}.")

        batch_size = x.shape[0]
        query = self.FC_Q(x)
        key = self.FC_K(x)
        value = self.FC_V(x)

        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        scores = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attention = torch.softmax(scores, dim=-1)
        output = attention @ value
        output = torch.cat(torch.split(output, batch_size, dim=0), dim=-1)
        return self.out_proj(output)


class TransformerBlock(nn.Module):
    """Post-normalization Transformer block.

    Input and output use the common shape ``[B, T, N, D]``. ``dim=1`` applies
    temporal attention and ``dim=2`` applies spatial attention.
    """

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention = MultiHeadSelfAttention(model_dim, num_heads)
        self.feed_forward = _make_ffn(model_dim, feed_forward_dim)
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, dim: int) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,T,N,D], got shape={tuple(x.shape)}.")
        if dim not in (1, 2):
            raise ValueError("TransformerBlock only supports dim=1 or dim=2.")

        x = x.transpose(dim, -2)
        residual = x
        x = self.ln1(residual + self.dropout1(self.attention(x)))
        residual = x
        x = self.ln2(residual + self.dropout2(self.feed_forward(x)))
        return x.transpose(dim, -2)


class FixedSpatialBlock(nn.Module):
    """Shared fixed-mixer scaffold for I-Trans, UD-Trans, and U-Trans.

    ``mode`` must be ``identity``, ``ud``, or ``uniform``. U-Trans alone has
    the ``u_fast`` switch:

    * ``u_fast=True`` computes the node mean and broadcasts it, using O(N)
      node-scale work and no N-by-N matrix;
    * ``u_fast=False`` explicitly constructs the row-uniform matrix.

    These two U-Trans paths are mathematically equivalent.
    """

    MODES = {"identity", "ud", "uniform"}

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        dropout: float,
        mode: str,
        fixed_matrix: Optional[Tensor] = None,
        u_fast: bool = True,
    ) -> None:
        super().__init__()
        mode = str(mode).lower().strip()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported fixed spatial mode: {mode!r}.")
        if mode == "ud" and fixed_matrix is None:
            raise ValueError("UD-Trans requires a precomputed fixed_matrix.")
        if mode != "ud" and fixed_matrix is not None:
            raise ValueError("fixed_matrix is used only by UD-Trans.")

        self.mode = mode
        self.u_fast = bool(u_fast)
        self.in_proj = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.feed_forward = _make_ffn(model_dim, feed_forward_dim)
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if fixed_matrix is None:
            self.register_buffer("fixed_matrix", None, persistent=False)
        else:
            matrix = torch.as_tensor(fixed_matrix, dtype=torch.float32)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(
                    "fixed_matrix must be square, got "
                    f"shape={tuple(matrix.shape)}."
                )
            if not torch.isfinite(matrix).all():
                raise ValueError("fixed_matrix must contain only finite values.")
            self.register_buffer("fixed_matrix", matrix, persistent=True)

    def _mix(self, value: Tensor) -> Tensor:
        num_nodes = value.shape[2]

        if self.mode == "identity":
            identity = torch.eye(
                num_nodes,
                dtype=value.dtype,
                device=value.device,
            )
            return torch.einsum("ij,btjd->btid", identity, value)

        if self.mode == "uniform":
            if self.u_fast:
                return value.mean(dim=2, keepdim=True).expand_as(value)
            uniform = torch.full(
                (num_nodes, num_nodes),
                1.0 / float(num_nodes),
                dtype=value.dtype,
                device=value.device,
            )
            return torch.einsum("ij,btjd->btid", uniform, value)

        if self.fixed_matrix is None:
            raise RuntimeError("UD-Trans fixed matrix is unavailable.")
        if self.fixed_matrix.shape[0] != num_nodes:
            raise ValueError(
                f"UD matrix has {self.fixed_matrix.shape[0]} nodes, "
                f"but input has {num_nodes}."
            )
        matrix = self.fixed_matrix.to(device=value.device, dtype=value.dtype)
        return torch.einsum("ij,btjd->btid", matrix, value)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,T,N,D], got shape={tuple(x.shape)}.")
        residual = x
        hidden = self.in_proj(x)
        hidden = self._mix(hidden)
        hidden = self.out_proj(hidden)
        hidden = self.dropout1(hidden)
        x = self.ln1(residual + hidden)

        residual = x
        hidden = self.feed_forward(x)
        hidden = self.dropout2(hidden)
        return self.ln2(residual + hidden)


class ResidualInterpolationAttention(nn.Module):
    """Multi-head spatial attention with RI parameterization.

    The residual-strength coefficient ``r`` is:

        A_eff(r) = (1 - r) U + r A_attn

    Therefore ``r=0`` is MH-U-Trans and ``r=1`` is S-Trans.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        residual_ratio: float,
    ) -> None:
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive.")
        if self.num_heads <= 0 or self.model_dim % self.num_heads != 0:
            raise ValueError(
                f"model_dim={self.model_dim} must be divisible by "
                f"num_heads={self.num_heads}."
            )

        self.head_dim = self.model_dim // self.num_heads
        self.residual_ratio = _validate_unit_interval(
            residual_ratio, "residual_ratio"
        )
        self.FC_Q = nn.Linear(self.model_dim, self.model_dim)
        self.FC_K = nn.Linear(self.model_dim, self.model_dim)
        self.FC_V = nn.Linear(self.model_dim, self.model_dim)
        self.out_proj = nn.Linear(self.model_dim, self.model_dim)

    def set_residual_ratio(self, residual_ratio: float) -> None:
        self.residual_ratio = _validate_unit_interval(
            residual_ratio, "residual_ratio"
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,T,N,D], got shape={tuple(x.shape)}.")

        batch_size = x.shape[0]
        query = self.FC_Q(x)
        key = self.FC_K(x)
        value = self.FC_V(x)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        scores = query @ key.transpose(-1, -2)
        raw_attention = torch.softmax(scores / math.sqrt(self.head_dim), dim=-1)

        ratio = self.residual_ratio
        if ratio == 1.0:
            effective_attention = raw_attention
        else:
            uniform = torch.full_like(
                raw_attention, 1.0 / float(raw_attention.shape[-1])
            )
            if ratio == 0.0:
                effective_attention = uniform
            else:
                effective_attention = (1.0 - ratio) * uniform + ratio * raw_attention

        output = effective_attention @ value
        output = torch.cat(torch.split(output, batch_size, dim=0), dim=-1)
        return self.out_proj(output)


class ResidualInterpolationBlock(nn.Module):
    """Shared spatial scaffold for S-Trans and RI-Trans."""

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        num_heads: int,
        dropout: float,
        residual_ratio: float,
    ) -> None:
        super().__init__()
        self.attention = ResidualInterpolationAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            residual_ratio=residual_ratio,
        )
        self.feed_forward = _make_ffn(model_dim, feed_forward_dim)
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def set_residual_ratio(self, residual_ratio: float) -> None:
        self.attention.set_residual_ratio(residual_ratio)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.ln1(residual + self.dropout1(self.attention(x)))
        residual = x
        return self.ln2(residual + self.dropout2(self.feed_forward(x)))


class OutputHead(nn.Module):
    """Map each node's encoded input window to future predictions."""

    def __init__(
        self,
        in_steps: int,
        model_dim: int,
        out_steps: int,
        output_dim: int,
        use_mixed_proj: bool = True,
    ) -> None:
        super().__init__()
        self.in_steps = int(in_steps)
        self.model_dim = int(model_dim)
        self.out_steps = int(out_steps)
        self.output_dim = int(output_dim)
        self.use_mixed_proj = bool(use_mixed_proj)
        if self.use_mixed_proj:
            self.output_proj = nn.Linear(
                self.in_steps * self.model_dim,
                self.out_steps * self.output_dim,
            )
        else:
            self.temporal_proj = nn.Linear(self.in_steps, self.out_steps)
            self.final_output_proj = nn.Linear(self.model_dim, self.output_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,T,N,D], got shape={tuple(x.shape)}.")
        batch, steps, nodes, model_dim = x.shape
        if steps != self.in_steps or model_dim != self.model_dim:
            raise ValueError(
                f"OutputHead expected T={self.in_steps}, D={self.model_dim}; "
                f"got T={steps}, D={model_dim}."
            )
        if self.use_mixed_proj:
            output = x.transpose(1, 2).reshape(batch, nodes, steps * model_dim)
            output = self.output_proj(output)
            return output.view(
                batch, nodes, self.out_steps, self.output_dim
            ).transpose(1, 2)
        output = x.transpose(1, 3)
        output = self.temporal_proj(output)
        return self.final_output_proj(output.transpose(1, 3))
