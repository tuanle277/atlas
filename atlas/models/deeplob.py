"""DeepLOB-style neural encoder for limit-order-book state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class DeepLOBEncoder(nn.Module):
    """
    Convolutional + LSTM encoder inspired by DeepLOB (Zhang et al.).

    Input: (batch, time, 4*depth) book feature tensors.
    Output: latent z_t and multi-horizon distribution heads.
    """

    def __init__(
        self,
        book_depth: int = 10,
        hidden: int = 64,
        n_horizons: int = 3,
        n_regimes: int = 6,
    ) -> None:
        super().__init__()
        in_feats = 4 * book_depth
        self.conv = nn.Sequential(
            nn.Conv1d(in_feats, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(32, hidden, batch_first=True)
        self.mu_head = nn.Linear(hidden, n_horizons)
        self.log_sigma_head = nn.Linear(hidden, n_horizons)
        self.fill_head = nn.Linear(hidden, 1)
        self.adverse_head = nn.Linear(hidden, 1)
        self.regime_head = nn.Linear(hidden, n_regimes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, T, F) → conv over feature dim as channels
        h = x.transpose(1, 2)  # (B, F, T)
        h = self.conv(h).transpose(1, 2)  # (B, T, 32)
        out, _ = self.lstm(h)
        z = out[:, -1, :]
        mu = self.mu_head(z)
        log_sigma = self.log_sigma_head(z)
        return {
            "latent": z,
            "mu": mu,
            "sigma": torch.exp(log_sigma).clamp(min=1e-6),
            "fill_prob": torch.sigmoid(self.fill_head(z)).squeeze(-1),
            "adverse_prob": torch.sigmoid(self.adverse_head(z)).squeeze(-1),
            "regime_logits": self.regime_head(z),
        }


@dataclass
class DeepLOBTrainer:
    """Minimal training loop for synthetic / research experiments."""

    model: DeepLOBEncoder
    lr: float = 1e-3

    def __post_init__(self) -> None:
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def step(self, x: torch.Tensor, y_mu: torch.Tensor) -> float:
        self.model.train()
        self.opt.zero_grad()
        out = self.model(x)
        # Gaussian NLL on first horizon
        mu = out["mu"][:, 0]
        sigma = out["sigma"][:, 0]
        nll = 0.5 * ((y_mu - mu) / sigma) ** 2 + torch.log(sigma)
        loss = nll.mean()
        loss.backward()
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        self.model.eval()
        t = torch.as_tensor(x, dtype=torch.float32)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        out = self.model(t)
        return {k: v.cpu().numpy() for k, v in out.items()}
