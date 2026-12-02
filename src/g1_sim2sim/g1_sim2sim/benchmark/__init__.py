"""Task 8 statistical benchmark engine."""

from .bisection import BisectionResult, ProbedPoint, find_robustness_radius
from .ablation_config import (
    AblationRunConfig,
    ExecutionBudget,
    FactorMapping,
    PolicySelection,
    ReportingConfig,
    ablation_profile_names,
    load_ablation_profile,
)
from .cache import CacheIdentityContext, ResultCache
from .config import (
    BenchmarkConfig,
    CommandBounds,
    EvaluationProtocol,
    ScenarioProfile,
    SearchConfig,
    TrackingThresholds,
    benchmark_preset_names,
    canonical_sha256,
    default_benchmark_config_path,
    load_benchmark_config,
)
from .criteria import AcceptanceDecision, evaluate_acceptance
from .evaluator import BatchEvaluationResult, evaluate_policy_batch
from .seed_ledger import SeedLedger, TrialScenario, derive_seed
from .stats_engine import (
    BatchMetrics,
    compute_batch_metrics,
    required_zero_fall_trials,
    wilson_score_interval,
)

__all__ = [
    "AcceptanceDecision",
    "AblationRunConfig",
    "BatchEvaluationResult",
    "BatchMetrics",
    "BenchmarkConfig",
    "BisectionResult",
    "CacheIdentityContext",
    "CommandBounds",
    "EvaluationProtocol",
    "ExecutionBudget",
    "FactorMapping",
    "PolicySelection",
    "ProbedPoint",
    "ReportingConfig",
    "ResultCache",
    "ScenarioProfile",
    "SearchConfig",
    "SeedLedger",
    "TrackingThresholds",
    "TrialScenario",
    "ablation_profile_names",
    "benchmark_preset_names",
    "canonical_sha256",
    "compute_batch_metrics",
    "default_benchmark_config_path",
    "derive_seed",
    "evaluate_acceptance",
    "evaluate_policy_batch",
    "find_robustness_radius",
    "load_ablation_profile",
    "load_benchmark_config",
    "required_zero_fall_trials",
    "wilson_score_interval",
]
