"""Temporal Transformer market-state encoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class MarketTransformer(nn.Module):
    """Transformer over LOB/event sequences → multi-horizon μ, σ."""

    def __init__(
        self,
        d_in: int = 40,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 2,
        n_horizons: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.mu = nn.Linear(d_model, n_horizons)
        self.log_sigma = nn.Linear(d_model, n_horizons)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.pos(self.proj(x))
        z = self.encoder(h)[:, -1, :]
        return {
            "latent": z,
            "mu": self.mu(z),
            "sigma": torch.exp(self.log_sigma(z)).clamp(min=1e-6),
        }
