"""Risk-Gated Selective Procedural Memory Admission via Matched Counterfactuals."""

from __future__ import annotations

from .calibration import (
    AdmissionDecision,
    CandidateEvaluation,
    ConformalMargins,
    CoverageReport,
    RiskGatedMemoryGate,
    SplitConformalCalibrator,
    conformal_quantile,
)
from .cards import (
    FIELD_NAMES,
    FrozenBankError,
    ProceduralCard,
    ProceduralCardBank,
    RetrievedCard,
    deduplicate_cards,
    sanitize_card,
    sanitize_text,
    tokenize,
)
from .counterfactual import (
    ConstraintAlignment,
    CounterfactualSimulator,
    MatchedCounterfactualLabel,
    RolloutBudget,
    TaskQuery,
    TrajectoryResult,
    TrajectoryStep,
    analyze_constraint_alignment,
    build_reference_cards,
    compute_trajectory_utility,
    generate_task_queries,
)
from .llm_adapter import TrajectoryLLMAdapter
from .selector import (
    FEATURE_NAMES,
    FitSummary,
    PairFeaturizer,
    SelectorGradients,
    SelectorPrediction,
    TrainingExample,
    TwoHeadSelector,
)

__all__ = [
    "AdmissionDecision",
    "CandidateEvaluation",
    "ConformalMargins",
    "ConstraintAlignment",
    "CounterfactualSimulator",
    "CoverageReport",
    "FEATURE_NAMES",
    "FIELD_NAMES",
    "FitSummary",
    "FrozenBankError",
    "MatchedCounterfactualLabel",
    "PairFeaturizer",
    "ProceduralCard",
    "ProceduralCardBank",
    "RetrievedCard",
    "RiskGatedMemoryGate",
    "RolloutBudget",
    "SelectorGradients",
    "SelectorPrediction",
    "SplitConformalCalibrator",
    "TaskQuery",
    "TrainingExample",
    "TrajectoryLLMAdapter",
    "TrajectoryResult",
    "TrajectoryStep",
    "TwoHeadSelector",
    "analyze_constraint_alignment",
    "build_reference_cards",
    "compute_trajectory_utility",
    "conformal_quantile",
    "deduplicate_cards",
    "generate_task_queries",
    "sanitize_card",
    "sanitize_text",
    "tokenize",
]

__version__ = "0.1.0"
