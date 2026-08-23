"""Unified forecasting model for PEMS sensor and grid traffic datasets."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from modules import (
    FixedSpatialBlock,
    OutputHead,
    ResidualInterpolationBlock,
    TransformerBlock,
)


SPATIAL_MODES = (
    "no_sab",
    "i_trans",
    "ud_trans",
    "u_trans",
    "s_trans",
    "ri_trans",
)


class InputEmbedding(nn.Module):
    """Build the fixed dataset-specific input representation.

    Canonical input channels produced by ``dataloader.py``:

    * PEMS: ``[flow, congestion, TOD, DOW]``;
    * grid: ``[inflow, outflow, TOD, DOW]``.
    """

    def __init__(
        self,
        data_type: str,
        num_nodes: int,
        in_steps: int,
        steps_per_day: int,
        flow_embedding_dim: int,
        congestion_embedding_dim: int,
        tod_embedding_dim: int,
        dow_embedding_dim: int,
        adaptive_embedding_dim: int,
    ) -> None:
        super().__init__()
        data_type = str(data_type).lower().strip()
        if data_type not in {"pems", "grid"}:
            raise ValueError("data_type must be 'pems' or 'grid'.")

        self.data_type = data_type
        self.num_nodes = int(num_nodes)
        self.in_steps = int(in_steps)
        self.steps_per_day = int(steps_per_day)
        if self.num_nodes <= 0 or self.in_steps <= 0 or self.steps_per_day <= 0:
            raise ValueError("num_nodes, in_steps, and steps_per_day must be positive.")

        dimensions = {
            "flow_embedding_dim": flow_embedding_dim,
            "congestion_embedding_dim": congestion_embedding_dim,
            "tod_embedding_dim": tod_embedding_dim,
            "dow_embedding_dim": dow_embedding_dim,
            "adaptive_embedding_dim": adaptive_embedding_dim,
        }
        for name, value in dimensions.items():
            if int(value) < 0:
                raise ValueError(f"{name} must be nonnegative.")
        if int(flow_embedding_dim) <= 0:
            raise ValueError("flow_embedding_dim must be positive.")

        self.flow_embedding_dim = int(flow_embedding_dim)
        self.congestion_embedding_dim = (
            int(congestion_embedding_dim) if data_type == "pems" else 0
        )
        self.tod_embedding_dim = int(tod_embedding_dim)
        self.dow_embedding_dim = int(dow_embedding_dim)
        self.adaptive_embedding_dim = int(adaptive_embedding_dim)

        flow_channels = 1 if data_type == "pems" else 2
        self.flow_proj = nn.Linear(flow_channels, self.flow_embedding_dim)
        self.c_proj: Optional[nn.Linear]
        if self.congestion_embedding_dim > 0:
            self.c_proj = nn.Linear(1, self.congestion_embedding_dim)
        else:
            self.c_proj = None

        if self.tod_embedding_dim > 0:
            self.tod_embedding: Optional[nn.Embedding] = nn.Embedding(
                self.steps_per_day, self.tod_embedding_dim
            )
        else:
            self.tod_embedding = None

        if self.dow_embedding_dim > 0:
            self.dow_embedding: Optional[nn.Embedding] = nn.Embedding(
                7, self.dow_embedding_dim
            )
        else:
            self.dow_embedding = None

        if self.adaptive_embedding_dim > 0:
            initializer = torch.rand if self.data_type == "pems" else torch.empty
            self.adaptive_embedding: Optional[nn.Parameter] = nn.Parameter(
                initializer(
                    self.in_steps,
                    self.num_nodes,
                    self.adaptive_embedding_dim,
                )
            )
            nn.init.xavier_uniform_(self.adaptive_embedding)
        else:
            self.register_parameter("adaptive_embedding", None)

        self.output_dim = (
            self.flow_embedding_dim
            + self.congestion_embedding_dim
            + self.tod_embedding_dim
            + self.dow_embedding_dim
            + self.adaptive_embedding_dim
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,T,N,F], got shape={tuple(x.shape)}.")
        batch, steps, nodes, features = x.shape
        if steps != self.in_steps or nodes != self.num_nodes:
            raise ValueError(
                f"Expected T={self.in_steps}, N={self.num_nodes}; "
                f"got T={steps}, N={nodes}."
            )
        if features < 4:
            raise ValueError(
                "Input must contain four canonical channels; "
                f"got F={features}."
            )

        if self.data_type == "pems":
            outputs = [self.flow_proj(x[..., 0:1])]
            if self.c_proj is not None:
                outputs.append(self.c_proj(x[..., 1:2]))
        else:
            outputs = [self.flow_proj(x[..., 0:2])]

        if self.tod_embedding is not None:
            tod = x[..., 2].round().long().clamp(0, self.steps_per_day - 1)
            outputs.append(self.tod_embedding(tod))

        if self.dow_embedding is not None:
            dow = x[..., 3].round().long().clamp(0, 6)
            outputs.append(self.dow_embedding(dow))

        if self.adaptive_embedding is not None:
            outputs.append(
                self.adaptive_embedding.unsqueeze(0).expand(batch, -1, -1, -1)
            )

        return torch.cat(outputs, dim=-1)


class UnifiedTrafficForecaster(nn.Module):
    """Four-stage model: representation, temporal encoder, spatial mixer, head.

    The output shape is ``[B, out_steps, N, output_dim]``.
    """

    def __init__(
        self,
        data_type: str,
        num_nodes: int,
        in_steps: int,
        out_steps: int,
        output_dim: int,
        steps_per_day: int,
        spatial_mode: str = "u_trans",
        flow_embedding_dim: int = 24,
        congestion_embedding_dim: int = 24,
        tod_embedding_dim: int = 24,
        dow_embedding_dim: int = 24,
        adaptive_embedding_dim: int = 80,
        feed_forward_dim: int = 256,
        num_heads: int = 4,
        temporal_layers: int = 3,
        spatial_layers: int = 1,
        dropout: float = 0.1,
        ud_matrix: Optional[Tensor] = None,
        u_fast: bool = True,
        residual_ratio: float = 1.0,
        front_compensation: bool = False,
        use_mixed_proj: bool = True,
    ) -> None:
        super().__init__()
        spatial_mode = str(spatial_mode).lower().strip()
        if spatial_mode not in SPATIAL_MODES:
            raise ValueError(
                f"Unknown spatial_mode={spatial_mode!r}; "
                f"choose from {SPATIAL_MODES}."
            )
        data_type = str(data_type).lower().strip()
        if data_type == "grid" and spatial_mode == "ud_trans":
            raise ValueError("UD-Trans is available only for PEMS datasets.")
        if spatial_mode == "ud_trans" and ud_matrix is None:
            raise ValueError("UD-Trans requires a precomputed ud_matrix.")
        if spatial_mode != "ud_trans" and ud_matrix is not None:
            raise ValueError("ud_matrix must be provided only for UD-Trans.")
        if front_compensation and spatial_mode not in {"s_trans", "ri_trans"}:
            raise ValueError(
                "Front global-mean compensation is defined only for "
                "S-Trans or RI-Trans."
            )
        if int(temporal_layers) <= 0:
            raise ValueError("temporal_layers must be positive.")
        if spatial_mode != "no_sab" and int(spatial_layers) <= 0:
            raise ValueError("spatial_layers must be positive with a spatial block.")

        self.data_type = data_type
        self.num_nodes = int(num_nodes)
        self.in_steps = int(in_steps)
        self.out_steps = int(out_steps)
        self.output_dim = int(output_dim)
        self.steps_per_day = int(steps_per_day)
        self.spatial_mode = spatial_mode
        self.u_fast = bool(u_fast)
        self.front_compensation = bool(front_compensation)
        self.use_mixed_proj = bool(use_mixed_proj)

        self.input_embedding = InputEmbedding(
            data_type=self.data_type,
            num_nodes=self.num_nodes,
            in_steps=self.in_steps,
            steps_per_day=self.steps_per_day,
            flow_embedding_dim=flow_embedding_dim,
            congestion_embedding_dim=congestion_embedding_dim,
            tod_embedding_dim=tod_embedding_dim,
            dow_embedding_dim=dow_embedding_dim,
            adaptive_embedding_dim=adaptive_embedding_dim,
        )
        self.model_dim = self.input_embedding.output_dim
        if self.model_dim % int(num_heads) != 0:
            raise ValueError(
                f"Combined model_dim={self.model_dim} must be divisible by "
                f"num_heads={num_heads}."
            )

        self.temporal_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    model_dim=self.model_dim,
                    feed_forward_dim=feed_forward_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(int(temporal_layers))
            ]
        )

        self.spatial_blocks = nn.ModuleList()
        if spatial_mode in {"i_trans", "ud_trans", "u_trans"}:
            fixed_mode = {
                "i_trans": "identity",
                "ud_trans": "ud",
                "u_trans": "uniform",
            }[spatial_mode]
            for _ in range(int(spatial_layers)):
                self.spatial_blocks.append(
                    FixedSpatialBlock(
                        model_dim=self.model_dim,
                        feed_forward_dim=feed_forward_dim,
                        dropout=dropout,
                        mode=fixed_mode,
                        fixed_matrix=ud_matrix if fixed_mode == "ud" else None,
                        u_fast=self.u_fast if fixed_mode == "uniform" else True,
                    )
                )
        elif spatial_mode in {"s_trans", "ri_trans"}:
            effective_ratio = 1.0 if spatial_mode == "s_trans" else residual_ratio
            for _ in range(int(spatial_layers)):
                self.spatial_blocks.append(
                    ResidualInterpolationBlock(
                        model_dim=self.model_dim,
                        feed_forward_dim=feed_forward_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        residual_ratio=effective_ratio,
                    )
                )

        self.output_head = OutputHead(
            in_steps=self.in_steps,
            model_dim=self.model_dim,
            out_steps=self.out_steps,
            output_dim=self.output_dim,
            use_mixed_proj=self.use_mixed_proj,
        )

    def set_residual_ratio(self, residual_ratio: float) -> None:
        """Set the RI strength used for fixed-checkpoint evaluation."""
        if self.spatial_mode not in {"s_trans", "ri_trans"}:
            raise RuntimeError(
                "Residual interpolation applies only to S-Trans or RI-Trans."
            )
        for block in self.spatial_blocks:
            if not isinstance(block, ResidualInterpolationBlock):
                raise RuntimeError("Unexpected non-RI spatial block.")
            block.set_residual_ratio(residual_ratio)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.input_embedding(x)
        for block in self.temporal_blocks:
            hidden = block(hidden, dim=1)

        if self.front_compensation and self.spatial_blocks:
            hidden = hidden + hidden.mean(dim=2, keepdim=True)

        for block in self.spatial_blocks:
            hidden = block(hidden)
        return self.output_head(hidden)
