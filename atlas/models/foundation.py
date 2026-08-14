"""Multimodal market-state foundation model — the complete encoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from atlas.models.deeplob import DeepLOBEncoder
from atlas.models.transformer import MarketTransformer


class MultimodalMarketModel(nn.Module):
    """
    LOB CNN/LSTM + event Transformer + vol/factor MLP + optional cross-asset
    → fused z_t → heads: μ_h, σ_h, Q_α, P(fill), P(adverse), σ̂, L̂, regime
    """

    def __init__(
        self,
        book_depth: int = 10,
        event_dim: int = 16,
        factor_dim: int = 8,
        hidden: int = 64,
        n_horizons: int = 7,
        n_quantiles: int = 5,
        n_regimes: int = 6,
    ) -> None:
        super().__init__()
        self.lob = DeepLOBEncoder(book_depth=book_depth, hidden=hidden, n_horizons=n_horizons, n_regimes=n_regimes)
        self.event_enc = MarketTransformer(d_in=event_dim, d_model=hidden, n_horizons=n_horizons)
        self.factor_mlp = nn.Sequential(
            nn.Linear(factor_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.mu = nn.Linear(hidden, n_horizons)
        self.log_sigma = nn.Linear(hidden, n_horizons)
        self.quantiles = nn.Linear(hidden, n_horizons * n_quantiles)
        self.fill = nn.Linear(hidden, 1)
        self.adverse = nn.Linear(hidden, 1)
        self.vol = nn.Linear(hidden, 1)
        self.liquidity = nn.Linear(hidden, 1)
        self.regime = nn.Linear(hidden, n_regimes)
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles

    def forward(
        self,
        lob_seq: torch.Tensor,
        event_seq: torch.Tensor,
        factors: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # lob_seq: (B, T, 4D), event_seq: (B, T, E), factors: (B, F)
        lob_out = self.lob(lob_seq)
        evt_out = self.event_enc(event_seq)
        fac = self.factor_mlp(factors)
        z = self.fuse(torch.cat([lob_out["latent"], evt_out["latent"], fac], dim=-1))
        B = z.size(0)
        q = self.quantiles(z).view(B, self.n_horizons, self.n_quantiles)
        # Enforce quantile monotonicity via cumsum softplus
        q = torch.cumsum(torch.nn.functional.softplus(q), dim=-1)
        q = q - q.mean(dim=-1, keepdim=True)  # center
        return {
            "latent": z,
            "mu": self.mu(z),
            "sigma": torch.exp(self.log_sigma(z)).clamp(min=1e-6),
            "quantiles": q,
            "fill_prob": torch.sigmoid(self.fill(z)).squeeze(-1),
            "adverse_prob": torch.sigmoid(self.adverse(z)).squeeze(-1),
            "vol": torch.nn.functional.softplus(self.vol(z)).squeeze(-1),
            "liquidity": torch.nn.functional.softplus(self.liquidity(z)).squeeze(-1),
            "regime_logits": self.regime(z),
            "regime_probs": torch.softmax(self.regime(z), dim=-1),
        }


@dataclass
class FoundationPredictor:
    """Numpy-friendly wrapper around MultimodalMarketModel."""

    model: MultimodalMarketModel
    horizons: tuple[str, ...] = ("100ms", "1s", "10s", "1min", "5min", "1h", "1d")
    quantile_levels: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)

    @torch.no_grad()
    def predict(
        self,
        lob_seq: np.ndarray,
        event_seq: np.ndarray,
        factors: np.ndarray,
    ) -> dict:
        self.model.eval()
        lob = torch.as_tensor(lob_seq, dtype=torch.float32)
        evt = torch.as_tensor(event_seq, dtype=torch.float32)
        fac = torch.as_tensor(factors, dtype=torch.float32)
        if lob.ndim == 2:
            lob = lob.unsqueeze(0)
        if evt.ndim == 2:
            evt = evt.unsqueeze(0)
        if fac.ndim == 1:
            fac = fac.unsqueeze(0)
        out = self.model(lob, evt, fac)
        return {k: v.cpu().numpy() for k, v in out.items()}
