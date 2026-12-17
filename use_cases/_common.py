"""Shared validation, counterfactual collection, and policy evaluation helpers for practical use cases."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from twin_memory_cache.calibration import RiskGatedMemoryGate
from twin_memory_cache.cards import ProceduralCardBank
from twin_memory_cache.counterfactual import (
    CounterfactualSimulator,
    RolloutBudget,
    TaskQuery,
    TrajectoryResult,
)
from twin_memory_cache.selector import PairFeaturizer, TrainingExample


def require_positive_int(value: object, name: str) -> int:
    """Validate that a parameter is a strictly positive integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def require_non_negative_int(value: object, name: str) -> int:
    """Validate that a parameter is a non-negative integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def require_int(value: object, name: str) -> int:
    """Validate that a parameter is an integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    """Validate that a parameter is a finite numeric value within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if (strict_min and num <= min_value) or (not strict_min and num < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must satisfy {name} {op} {min_value}, got {num}.")
    if max_value is not None:
        if (strict_max and num >= max_value) or (not strict_max and num > max_value):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must satisfy {name} {op} {max_value}, got {num}.")
    return num


def validate_eval_seeds(eval_seeds: Sequence[int]) -> tuple[int, ...]:
    """Validate and freeze a non-empty sequence of integer rollout seeds."""
    if isinstance(eval_seeds, (str, bytes)):
        raise ValueError("eval_seeds must be a non-empty sequence of integers.")
    seeds = tuple(require_int(s, "eval_seeds element") for s in eval_seeds)
    if not seeds:
        raise ValueError("eval_seeds must contain at least one integer seed.")
    return seeds


def finite_or_none(value: float, digits: int = 6) -> float | None:
    """Convert a float to a rounded JSON-safe number, mapping +/-inf to None."""
    if not math.isfinite(value):
        return None
    return round(float(value), digits)


def collect_training_examples(
    queries: Sequence[TaskQuery],
    bank: ProceduralCardBank,
    simulator: CounterfactualSimulator,
    featurizer: PairFeaturizer,
    *,
    top_k: int,
    eval_seeds: Sequence[int],
    budget: RolloutBudget | None = None,
) -> list[TrainingExample]:
    """Collect matched counterfactual TrainingExample records for top-k candidates per query."""
    examples: list[TrainingExample] = []
    for query in queries:
        retrieved = bank.retrieve(query.text, top_k=top_k)
        for rc in retrieved:
            lbl = simulator.label_pair(query, rc.card, seeds=eval_seeds, budget=budget)
            feats = featurizer.featurize(query.text, rc, bank=bank)
            examples.append(
                TrainingExample(
                    features=feats,
                    delta_u_bar=lbl.delta_u_bar,
                    harm_h=lbl.harm_h,
                    query_id=query.query_id,
                    card_id=rc.card.card_id,
                )
            )
    return examples


def collect_exchangeable_examples(
    queries: Sequence[TaskQuery],
    bank: ProceduralCardBank,
    simulator: CounterfactualSimulator,
    featurizer: PairFeaturizer,
    *,
    top_k: int,
    eval_seeds: Sequence[int],
    sample_seed: int,
    budget: RolloutBudget | None = None,
) -> list[TrainingExample]:
    """Sample one retrieved candidate per independent query for exchangeable conformal calibration."""
    rng = random.Random(sample_seed)
    examples: list[TrainingExample] = []
    for query in queries:
        retrieved = bank.retrieve(query.text, top_k=top_k)
        if not retrieved:
            continue
        rc = retrieved[rng.randrange(len(retrieved))]
        lbl = simulator.label_pair(query, rc.card, seeds=eval_seeds, budget=budget)
        feats = featurizer.featurize(query.text, rc, bank=bank)
        examples.append(
            TrainingExample(
                features=feats,
                delta_u_bar=lbl.delta_u_bar,
                harm_h=lbl.harm_h,
                query_id=query.query_id,
                card_id=rc.card.card_id,
            )
        )
    return examples


def precompute_baseline_rollouts(
    queries: Sequence[TaskQuery],
    simulator: CounterfactualSimulator,
    *,
    eval_seeds: Sequence[int],
    budget: RolloutBudget | None = None,
) -> dict[str, tuple[TrajectoryResult, ...]]:
    """Precompute no-memory baseline trajectories T(x, 0, s) once per query across eval_seeds."""
    return {
        query.query_id: tuple(
            simulator.simulate_rollout(query, None, seed=s, budget=budget)
            for s in eval_seeds
        )
        for query in queries
    }


def evaluate_policy_stream(
    queries: Sequence[TaskQuery],
    gate: RiskGatedMemoryGate,
    simulator: CounterfactualSimulator,
    *,
    policy: str,
    eval_seeds: Sequence[int],
    baseline_runs: dict[str, tuple[TrajectoryResult, ...]],
    budget: RolloutBudget | None = None,
) -> dict[str, Any]:
    """Evaluate a memory admission policy across queries with matched CRN counterfactual rollouts."""
    if not queries:
        raise ValueError("queries must be non-empty for policy evaluation.")

    k_seeds = float(len(eval_seeds))
    admitted_count = 0
    reranked_count = 0
    harm_gate_only_blocks = 0
    total_acc = 0.0
    total_util = 0.0
    total_delta_u = 0.0
    total_harm = 0
    total_cost = 0.0
    decisions: list[dict[str, Any]] = []

    for query in queries:
        decision = gate.select_by_policy(query.text, policy)
        harm_gate_only_blocks += sum(
            1 for ev in decision.candidates if ev.passes_utility_gate and not ev.passes_harm_gate
        )
        base_runs = baseline_runs[query.query_id]
        mean_u0 = sum(r.utility_u for r in base_runs) / k_seeds
        mean_y0 = sum(r.outcome_y for r in base_runs) / k_seeds

        if decision.admitted_card is None:
            runs = base_runs
        else:
            admitted_count += 1
            if decision.admitted_rank is not None and decision.admitted_rank > 1:
                reranked_count += 1
            runs = tuple(
                simulator.simulate_rollout(query, decision.admitted_card, seed=s, budget=budget)
                for s in eval_seeds
            )

        mean_y = sum(r.outcome_y for r in runs) / k_seeds
        mean_u = sum(r.utility_u for r in runs) / k_seeds
        mean_c = sum(r.cost_c for r in runs) / k_seeds
        delta_u = mean_u - mean_u0

        harm_seeds = sum(
            1
            for r_m, r_0 in zip(runs, base_runs)
            if (r_0.outcome_y > r_m.outcome_y) or ((r_m.utility_u - r_0.utility_u) < -simulator.harm_margin)
        )
        is_harm = (
            decision.admitted_card is not None
            and (
                (mean_y0 > mean_y)
                or (delta_u < -simulator.harm_margin)
                or (harm_seeds / k_seeds >= 0.5)
            )
        )

        total_acc += mean_y
        total_util += mean_u
        total_delta_u += delta_u
        total_cost += mean_c
        if is_harm:
            total_harm += 1

        decisions.append(
            {
                "query_id": query.query_id,
                "admitted_card_id": decision.admitted_card.card_id if decision.admitted_card else None,
                "admitted_rank": decision.admitted_rank,
                "delta_u": round(delta_u, 6),
                "is_harm": is_harm,
                "top1_card_id": decision.candidates[0].retrieved.card.card_id if decision.candidates else None,
                "top1_lexical_score": round(decision.candidates[0].retrieved.lexical_score, 6)
                if decision.candidates
                else 0.0,
                "top1_upper_harm_risk": finite_or_none(decision.candidates[0].upper_harm_risk)
                if decision.candidates
                else None,
            }
        )

    n_q = float(len(queries))
    return {
        "policy": policy,
        "n_queries": len(queries),
        "admitted_count": admitted_count,
        "reranked_count": reranked_count,
        "harm_count": total_harm,
        "harm_gate_only_blocks": harm_gate_only_blocks,
        "admission_rate": round(admitted_count / n_q, 6),
        "reranked_rate": round(reranked_count / n_q, 6),
        "accuracy": round(total_acc / n_q, 6),
        "mean_utility": round(total_util / n_q, 6),
        "mean_delta_u": round(total_delta_u / n_q, 6),
        "directional_harm_rate": round(total_harm / n_q, 6),
        "mean_cost": round(total_cost / n_q, 6),
        "decisions": decisions,
    }
