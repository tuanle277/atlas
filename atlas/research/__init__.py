"""Research infrastructure package."""

from atlas.research.attribution import AttributionEngine, AttributionRecord
from atlas.research.benchmark import AlphaRecoveryBenchmark, BenchmarkResult
from atlas.research.desk import PromotionMemo, ResearchDesk
from atlas.research.diagnostics import (
    AblationResult,
    CapacityCurve,
    CostSensitivity,
    DecayCurve,
    capacity_analysis,
    cost_sensitivity,
    estimate_alpha_decay,
    expert_ablation,
)
from atlas.research.discovery import DiscoveryEngine, build_discovery_engine
from atlas.research.identify import IdentificationLab, build_identification_lab
from atlas.research.integrity import IntegritySuite, build_integrity_suite
from atlas.research.leakage import LeakageAuditReport, LeakageAuditor
from atlas.research.metrics import DeskMetrics, compute_desk_metrics
from atlas.research.scores import FrontierScores, compute_frontier_scores
from atlas.research.passport import AlphaPassport, build_alpha_passport
from atlas.research.online import OnlineCalibrator
from atlas.research.registry import ExperimentRecord, ModelRegistry, ModelVersion
from atlas.research.stats import (
    PurgedWalkForward,
    bootstrap_metric,
    deflated_sharpe_ratio,
    information_coefficient,
    probabilistic_sharpe_ratio,
    rank_ic,
    sharpe_ratio,
)
from atlas.research.tca import TCABreakdown, TCAEngine
from atlas.research.train import TrainConfig, train_lob_model
from atlas.research.validation import (
    PerformanceReport,
    PnLAttribution,
    WalkForwardCV,
    WalkForwardSplit,
    compute_metrics,
    point_in_time_join,
)

__all__ = [
    "AlphaPassport",
    "AblationResult",
    "AlphaRecoveryBenchmark",
    "AttributionEngine",
    "AttributionRecord",
    "BenchmarkResult",
    "CapacityCurve",
    "CostSensitivity",
    "DecayCurve",
    "DeskMetrics",
    "DiscoveryEngine",
    "FrontierScores",
    "IdentificationLab",
    "IntegritySuite",
    "LeakageAuditReport",
    "LeakageAuditor",
    "ModelRegistry",
    "ModelVersion",
    "OnlineCalibrator",
    "PerformanceReport",
    "PnLAttribution",
    "PromotionMemo",
    "PurgedWalkForward",
    "ResearchDesk",
    "TCABreakdown",
    "TCAEngine",
    "TrainConfig",
    "WalkForwardCV",
    "WalkForwardSplit",
    "bootstrap_metric",
    "build_alpha_passport",
    "build_discovery_engine",
    "build_identification_lab",
    "build_integrity_suite",
    "capacity_analysis",
    "compute_desk_metrics",
    "compute_frontier_scores",
    "compute_metrics",
    "cost_sensitivity",
    "deflated_sharpe_ratio",
    "estimate_alpha_decay",
    "expert_ablation",
    "information_coefficient",
    "point_in_time_join",
    "probabilistic_sharpe_ratio",
    "rank_ic",
    "sharpe_ratio",
    "train_lob_model",
]
