"""Practical real-world use cases exercising twin-trajectory-memory-cache end-to-end."""

from __future__ import annotations

from typing import Any, Callable

from .distribution_shift_guard import (
    SLUG as SHIFT_SLUG,
    SUMMARY as SHIFT_SUMMARY,
    TITLE as SHIFT_TITLE,
    default_cloud_ci_cards,
    evaluate_shift_recalibration,
    generate_regime_queries,
    run_distribution_shift_guard,
)
from .incident_runbook_admission import (
    SLUG as INCIDENT_SLUG,
    SUMMARY as INCIDENT_SUMMARY,
    TITLE as INCIDENT_TITLE,
    RawIncidentRunbook,
    build_sre_runbook_bank,
    default_sre_runbook_logs,
    generate_sre_incidents,
    run_incident_runbook_admission,
)
from .policy_risk_frontier import (
    SLUG as FRONTIER_SLUG,
    SUMMARY as FRONTIER_SUMMARY,
    TITLE as FRONTIER_TITLE,
    OperatingProfile,
    default_data_pipeline_cards,
    default_operating_profiles,
    evaluate_operating_frontier,
    generate_pipeline_queries,
    run_policy_risk_frontier,
)

USE_CASE_REGISTRY: tuple[tuple[str, str, str, Callable[..., dict[str, Any]]], ...] = (
    (INCIDENT_SLUG, INCIDENT_TITLE, INCIDENT_SUMMARY, run_incident_runbook_admission),
    (FRONTIER_SLUG, FRONTIER_TITLE, FRONTIER_SUMMARY, run_policy_risk_frontier),
    (SHIFT_SLUG, SHIFT_TITLE, SHIFT_SUMMARY, run_distribution_shift_guard),
)


def run_all_use_cases(seed: int = 42, only: str | None = None) -> dict[str, Any]:
    """Execute all (or one selected) practical use cases deterministically and return JSON-safe results."""
    valid_slugs = {slug for slug, _, _, _ in USE_CASE_REGISTRY}
    if only is not None and only not in valid_slugs:
        raise ValueError(f"Unknown use-case slug '{only}'. Valid slugs: {sorted(valid_slugs)}.")

    executed: list[dict[str, Any]] = []
    for slug, _, _, runner in USE_CASE_REGISTRY:
        if only is not None and slug != only:
            continue
        executed.append(runner(seed=seed))
    return {"use_cases": executed}


__all__ = [
    "OperatingProfile",
    "RawIncidentRunbook",
    "USE_CASE_REGISTRY",
    "build_sre_runbook_bank",
    "default_cloud_ci_cards",
    "default_data_pipeline_cards",
    "default_operating_profiles",
    "default_sre_runbook_logs",
    "evaluate_operating_frontier",
    "evaluate_shift_recalibration",
    "generate_pipeline_queries",
    "generate_regime_queries",
    "generate_sre_incidents",
    "run_all_use_cases",
    "run_distribution_shift_guard",
    "run_incident_runbook_admission",
    "run_policy_risk_frontier",
]
