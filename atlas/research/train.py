"""LOB model training entrypoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from atlas.models.deeplob import DeepLOBEncoder
from atlas.models.transformer import MarketTransformer
from atlas.research.registry import ExperimentRecord, ModelRegistry


class LobSequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[i], self.y[i]


def make_synthetic_lob_data(
    n: int = 512,
    t: int = 32,
    depth: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, t, 4 * depth)).astype(np.float32)
    imb = x[:, -1, 1] - x[:, -1, 3]
    y = (0.001 * imb + rng.normal(0, 0.0005, n)).astype(np.float32)
    return x, y


@dataclass
class TrainConfig:
    model: str = "deeplob"
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    registry_root: str = "data/lake/models"


def train_lob_model(cfg: TrainConfig | None = None) -> dict:
    cfg = cfg or TrainConfig()
    x, y = make_synthetic_lob_data()
    loader = DataLoader(LobSequenceDataset(x, y), batch_size=cfg.batch_size, shuffle=True)

    model: torch.nn.Module
    if cfg.model == "transformer":
        model = MarketTransformer(d_in=40, n_horizons=1)
    else:
        model = DeepLOBEncoder(book_depth=10, n_horizons=1)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    losses: list[float] = []
    model.train()
    for _ in range(cfg.epochs):
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            opt.zero_grad()
            out = model(xb)
            mu, sigma = out["mu"][:, 0], out["sigma"][:, 0]
            loss = (0.5 * ((yb - mu) / sigma) ** 2 + torch.log(sigma)).mean()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))

    reg = ModelRegistry(Path(cfg.registry_root))
    exp_id = ModelRegistry.config_hash({"model": cfg.model, "epochs": cfg.epochs})
    reg.log_experiment(
        ExperimentRecord(
            experiment_id=exp_id,
            git_commit="local",
            dataset_version="synthetic_v1",
            universe=["SYN"],
            start_date="2024-01-01",
            end_date="2024-12-31",
            feature_version="lob_v1",
            label_version="1s_logret",
            model_config={"arch": cfg.model},
            seed=0,
            optimizer_config={"lr": cfg.lr},
            execution_config={},
            cost_model_version="v1",
            metrics={"final_nll": losses[-1]},
            stage="TRAIN",
        )
    )
    meta = reg.register_model(cfg.model, model, {"nll": losses[-1]}, exp_id, stage="challenger")
    if reg.get_champion(cfg.model) is None:
        reg.promote(meta.model_id, "champion")
    return {"losses": losses, "model_id": meta.model_id, "nll": losses[-1]}
