"""Minimal PyTorch building blocks for MCFM-HDC integration."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / max(1, half - 1))
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return self.mlp(emb)


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * 7
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=padding, dilation=dilation),
            nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 1, num_channels=channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MCFMHDCBackbone(nn.Module):
    """Temporal-convolution velocity field for masked conditional flow matching."""

    def __init__(
        self,
        n_channels: int,
        hidden_dim: int = 64,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.input = nn.Conv1d(3 * n_channels, hidden_dim, kernel_size=1)
        self.time = SinusoidalTimeEmbedding(hidden_dim)
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden_dim, dilation=d, dropout=dropout) for d in (1, 2, 4, 8)]
        )
        self.out = nn.Sequential(nn.SiLU(), nn.Conv1d(hidden_dim, n_channels, kernel_size=1))

    def forward(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        observed: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([y_t, observed, mask], dim=1)
        h = self.input(x)
        time = self.time(t).unsqueeze(-1)
        h = h + time
        for block in self.blocks:
            h = block(h)
        return self.out(h)


def hard_data_consistency(state: torch.Tensor, observed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return mask * observed + (1.0 - mask) * state


def flow_matching_loss(
    model: MCFMHDCBackbone,
    clean: torch.Tensor,
    observed: torch.Tensor,
    mask: torch.Tensor,
    t: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    batch = clean.shape[0]
    if t is None:
        t = torch.rand(batch, device=clean.device, dtype=clean.dtype)
    if noise is None:
        noise = torch.randn_like(clean)
    y_t = (1.0 - t[:, None, None]) * noise + t[:, None, None] * clean
    target_velocity = clean - noise
    pred = model(y_t, t, observed, mask)
    missing = 1.0 - mask
    return torch.mean(((pred - target_velocity) * missing) ** 2)


@torch.no_grad()
def euler_sample(
    model: MCFMHDCBackbone,
    observed: torch.Tensor,
    mask: torch.Tensor,
    steps: int = 20,
    hard_consistency: bool = True,
) -> torch.Tensor:
    state = torch.randn_like(observed)
    if hard_consistency:
        state = hard_data_consistency(state, observed, mask)
    dt = 1.0 / float(steps)
    for idx in range(steps):
        t = torch.full((observed.shape[0],), idx / float(steps), device=observed.device)
        velocity = model(state, t, observed, mask)
        state = state + dt * velocity
        if hard_consistency:
            state = hard_data_consistency(state, observed, mask)
    return state

