"""Cross-asset graph attention network for residual alpha."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """
    h'_i = Σ_{j ∈ N(i)} α_ij W h_j
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (N, F), adj: (N, N) in {0,1} or weights
        wh = self.W(h)
        n = wh.size(0)
        wh_i = wh.unsqueeze(1).expand(-1, n, -1)
        wh_j = wh.unsqueeze(0).expand(n, -1, -1)
        e = self.a(torch.cat([wh_i, wh_j], dim=-1)).squeeze(-1)
        e = e.masked_fill(adj <= 0, -1e9)
        alpha = F.softmax(e, dim=1)
        alpha = self.dropout(alpha)
        return torch.relu(alpha @ wh)


class CrossAssetGNN(nn.Module):
    """Encoder over asset graph → per-asset expected residual return."""

    def __init__(self, in_dim: int = 8, hidden: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers.append(GraphAttentionLayer(d, hidden))
            d = hidden
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, adj)
        return self.head(h).squeeze(-1)


def correlation_graph(returns: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Build adjacency from |corr| > threshold (with self-loops)."""
    c = np.corrcoef(returns, rowvar=False)
    adj = (np.abs(c) >= threshold).astype(np.float64)
    np.fill_diagonal(adj, 1.0)
    return adj


def sector_graph(n: int, sector_ids: list[int]) -> np.ndarray:
    adj = np.eye(n)
    for i in range(n):
        for j in range(n):
            if sector_ids[i] == sector_ids[j]:
                adj[i, j] = 1.0
    return adj


@dataclass
class GNNTrainer:
    model: CrossAssetGNN
    lr: float = 1e-3

    def __post_init__(self) -> None:
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def step(self, x: torch.Tensor, adj: torch.Tensor, y: torch.Tensor) -> float:
        self.model.train()
        self.opt.zero_grad()
        pred = self.model(x, adj)
        loss = F.mse_loss(pred, y)
        loss.backward()
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def predict(self, x: np.ndarray, adj: np.ndarray) -> np.ndarray:
        self.model.eval()
        xt = torch.as_tensor(x, dtype=torch.float32)
        at = torch.as_tensor(adj, dtype=torch.float32)
        return self.model(xt, at).cpu().numpy()
