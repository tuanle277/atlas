"""Offline RL for execution control only (not blanket PnL RL)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExecutionActor(nn.Module):
    """π(v | E_t) — maps execution state → trade rate in [0, 1] of remaining."""

    def __init__(self, state_dim: int = 7, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class ExecutionCritic(nn.Module):
    def __init__(self, state_dim: int = 7, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a.unsqueeze(-1)], dim=-1)).squeeze(-1)


@dataclass
class ExecutionTransition:
    state: np.ndarray
    action: float
    reward: float
    next_state: np.ndarray
    done: bool


@dataclass
class OfflineExecutionDataset:
    """Logged AC/VWAP/POV trajectories for offline policy learning."""

    transitions: list[ExecutionTransition] = field(default_factory=list)

    def add(self, t: ExecutionTransition) -> None:
        self.transitions.append(t)

    def as_tensors(self) -> tuple[torch.Tensor, ...]:
        s = torch.as_tensor(np.stack([t.state for t in self.transitions]), dtype=torch.float32)
        a = torch.as_tensor([t.action for t in self.transitions], dtype=torch.float32)
        r = torch.as_tensor([t.reward for t in self.transitions], dtype=torch.float32)
        ns = torch.as_tensor(np.stack([t.next_state for t in self.transitions]), dtype=torch.float32)
        d = torch.as_tensor([float(t.done) for t in self.transitions], dtype=torch.float32)
        return s, a, r, ns, d

    @classmethod
    def from_almgren_chriss(
        cls,
        n_episodes: int = 50,
        n_steps: int = 20,
        seed: int = 0,
    ) -> OfflineExecutionDataset:
        """Generate synthetic expert trajectories from AC-like schedules + noise."""
        rng = np.random.default_rng(seed)
        ds = cls()
        for _ in range(n_episodes):
            x = 1.0
            sigma = 0.01 + 0.01 * rng.random()
            for t in range(n_steps):
                remaining_frac = x
                # Expert: front-load mildly
                kappa = 2.0
                T = 1.0
                tt = t / n_steps
                target = np.sinh(kappa * (1 - tt)) / np.sinh(kappa) if kappa > 0 else (1 - tt)
                action = float(np.clip(remaining_frac - target, 0, remaining_frac) + 1e-6)
                action = float(np.clip(action / max(remaining_frac, 1e-6), 0, 1))
                spread = 0.01 * rng.uniform(0.5, 2)
                ofi = rng.normal(0, 1)
                state = np.array(
                    [remaining_frac, spread, ofi * 0.1, sigma, 1 - tt, action, 0.5],
                    dtype=np.float64,
                )
                impact = 0.1 * action**2
                risk = 0.05 * sigma**2 * remaining_frac**2
                reward = -impact - risk - 0.01 * spread * action
                x = max(0.0, x * (1 - action))
                next_state = np.array(
                    [x, spread, ofi * 0.1, sigma, max(0, 1 - (t + 1) / n_steps), 0.0, 0.5],
                    dtype=np.float64,
                )
                ds.add(
                    ExecutionTransition(
                        state=state,
                        action=action,
                        reward=float(reward),
                        next_state=next_state,
                        done=t == n_steps - 1 or x < 1e-4,
                    )
                )
                if x < 1e-4:
                    break
        return ds


@dataclass
class OfflineExecutionLearner:
    """
    Conservative Q-learning / behavior-cloned actor for execution.
    Does NOT optimize portfolio PnL — only execution cost given a parent order.
    """

    actor: ExecutionActor = field(default_factory=ExecutionActor)
    critic: ExecutionCritic = field(default_factory=ExecutionCritic)
    gamma: float = 0.99
    lr: float = 1e-3

    def __post_init__(self) -> None:
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)

    def fit(self, data: OfflineExecutionDataset, epochs: int = 20, batch: int = 64) -> list[float]:
        s, a, r, ns, d = data.as_tensors()
        n = len(s)
        losses = []
        for _ in range(epochs):
            idx = torch.randint(0, n, (min(batch, n),))
            sb, ab, rb, nsb, db = s[idx], a[idx], r[idx], ns[idx], d[idx]
            with torch.no_grad():
                next_a = self.actor(nsb)
                target = rb + self.gamma * (1 - db) * self.critic(nsb, next_a)
            q = self.critic(sb, ab)
            c_loss = F.mse_loss(q, target)
            self.c_opt.zero_grad()
            c_loss.backward()
            self.c_opt.step()

            # Advantage-weighted behavior cloning
            with torch.no_grad():
                adv = self.critic(sb, ab) - self.critic(sb, self.actor(sb))
                w = torch.softmax(adv, dim=0)
            pred_a = self.actor(sb)
            a_loss = (w * (pred_a - ab).pow(2)).sum()
            self.a_opt.zero_grad()
            a_loss.backward()
            self.a_opt.step()
            losses.append(float(c_loss.item() + a_loss.item()))
        return losses

    @torch.no_grad()
    def act(self, state: np.ndarray) -> float:
        self.actor.eval()
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        return float(self.actor(s).item())
