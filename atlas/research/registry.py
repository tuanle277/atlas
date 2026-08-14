"""Champion/challenger model registry with experiment tracking."""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import torch.nn as nn


@dataclass
class ExperimentRecord:
    experiment_id: str
    git_commit: str
    dataset_version: str
    universe: list[str]
    start_date: str
    end_date: str
    feature_version: str
    label_version: str
    model_config: dict[str, Any]
    seed: int
    optimizer_config: dict[str, Any]
    execution_config: dict[str, Any]
    cost_model_version: str
    metrics: dict[str, float]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stage: str = "RESEARCH"  # RESEARCH→…→PRODUCTION


@dataclass
class ModelVersion:
    model_id: str
    name: str
    version: str
    path: str
    metrics: dict[str, float]
    stage: str  # champion | challenger | archived
    experiment_id: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class ModelRegistry:
    """
    File-backed registry (MLflow-compatible layout under models/).
    Lifecycle: RESEARCH → TRAIN → VALIDATE → BACKTEST → STRESS → PAPER
               → SHADOW → CANARY → PRODUCTION
    """

    root: Path
    stages: tuple[str, ...] = (
        "RESEARCH",
        "TRAIN",
        "VALIDATE",
        "BACKTEST",
        "STRESS",
        "PAPER",
        "SHADOW",
        "CANARY",
        "PRODUCTION",
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        (self.root / "experiments").mkdir(parents=True, exist_ok=True)
        (self.root / "artifacts").mkdir(parents=True, exist_ok=True)
        (self.root / "registry.json").touch(exist_ok=True)
        if not self.root.joinpath("registry.json").read_text().strip():
            self._save_registry({"models": [], "champion": None})

    def _save_registry(self, data: dict) -> None:
        (self.root / "registry.json").write_text(json.dumps(data, indent=2))

    def _load_registry(self) -> dict:
        return json.loads((self.root / "registry.json").read_text() or '{"models":[],"champion":null}')

    def log_experiment(self, exp: ExperimentRecord) -> Path:
        path = self.root / "experiments" / f"{exp.experiment_id}.json"
        path.write_text(json.dumps(asdict(exp), indent=2))
        return path

    def register_model(
        self,
        name: str,
        model: nn.Module,
        metrics: dict[str, float],
        experiment_id: str,
        stage: str = "challenger",
    ) -> ModelVersion:
        version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        model_id = str(uuid4())
        art = self.root / "artifacts" / name / version
        art.mkdir(parents=True, exist_ok=True)
        weights = art / "model.pt"
        torch.save(model.state_dict(), weights)
        meta = ModelVersion(
            model_id=model_id,
            name=name,
            version=version,
            path=str(weights),
            metrics=metrics,
            stage=stage,
            experiment_id=experiment_id,
        )
        reg = self._load_registry()
        reg["models"].append(asdict(meta))
        self._save_registry(reg)
        (art / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
        return meta

    def promote(self, model_id: str, to_stage: str = "champion") -> ModelVersion:
        reg = self._load_registry()
        found = None
        for m in reg["models"]:
            if m["model_id"] == model_id:
                if to_stage == "champion":
                    for o in reg["models"]:
                        if o["name"] == m["name"] and o["stage"] == "champion":
                            o["stage"] = "archived"
                    reg["champion"] = model_id
                m["stage"] = to_stage
                found = m
                break
        if found is None:
            raise KeyError(model_id)
        self._save_registry(reg)
        return ModelVersion(**found)

    def get_champion(self, name: str) -> ModelVersion | None:
        reg = self._load_registry()
        for m in reg["models"]:
            if m["name"] == name and m["stage"] == "champion":
                return ModelVersion(**m)
        return None

    def shadow_compare(self, champion_metric: float, challenger_metric: float, higher_better: bool = True) -> str:
        if higher_better:
            return "promote" if challenger_metric > champion_metric else "keep"
        return "promote" if challenger_metric < champion_metric else "keep"

    @staticmethod
    def config_hash(cfg: dict) -> str:
        blob = json.dumps(cfg, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]
