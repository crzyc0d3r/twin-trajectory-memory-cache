"""Use Case 2: SLA risk-budget operating point selection across a conformal Pareto frontier."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

from twin_memory_cache.calibration import (
    ConformalMargins,
    RiskGatedMemoryGate,
    SplitConformalCalibrator,
    conformal_quantile,
)
from twin_memory_cache.cards import ProceduralCard, ProceduralCardBank
from twin_memory_cache.counterfactual import (
    CounterfactualSimulator,
    RolloutBudget,
    TaskQuery,
    TrajectoryResult,
)
from twin_memory_cache.selector import PairFeaturizer, TrainingExample, TwoHeadSelector

from ._common import (
    collect_exchangeable_examples,
    collect_training_examples,
    evaluate_policy_stream,
    finite_or_none,
    precompute_baseline_rollouts,
    require_finite_float,
    require_int,
    require_non_negative_int,
    require_positive_int,
    validate_eval_seeds,
)

SLUG = "policy_risk_frontier"
TITLE = "SLA Risk-Budget Operating Point Selection (Conformal Pareto Frontier)"
SUMMARY = (
    "Sweeps conformal miscoverage and dual utility/harm thresholds on a validation frontier to select "
    "the highest-utility operating point meeting a strict directional-harm SLA, verified on untouched held-out queries."
)


@dataclass(frozen=True)
class OperatingProfile:
    """Candidate risk-gate configuration pairing conformal alpha with utility/harm thresholds."""

    name: str
    alpha: float
    tau_u: float
    tau_h: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("OperatingProfile.name must be a non-empty string.")
        require_finite_float(self.alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
        require_finite_float(self.tau_u, "tau_u")
        require_finite_float(self.tau_h, "tau_h", min_value=0.0, max_value=1.0)


def default_data_pipeline_cards() -> tuple[ProceduralCard, ...]:
    """Return 8 domain-specific enterprise data-pipeline and financial-settlement procedural cards."""
    return (
        ProceduralCard(
            card_id="etl-ledger-transactional-merge",
            trigger_pattern="reconcile settlement ledger batch entries upsert warehouse financial table",
            strategy_summary="Stage settlement batch and execute single transactional merge keyed on ledger entry id.",
            preconditions="writable primary financial warehouse instance supporting transactional merge and unique constraint",
            pitfalls="Aborts on read-only reporting replica or autocommit session lacking transaction support.",
            verification_step="Assert balanced debit-credit sum and zero duplicate ledger keys post-commit.",
        ),
        ProceduralCard(
            card_id="etl-replica-partition-export",
            trigger_pattern="export daily audit slices reporting",
            strategy_summary="Push bounded date filter onto partitioned covering index on reporting replica and stream slices.",
            preconditions="read-only replica with partitioned covering index and bounded date window",
            pitfalls="Triggers full-table scan timeout on unindexed raw blobs or unbounded cross-shard history.",
            verification_step="Confirm index-only scan plan and exact reconciliation of exported row totals.",
        ),
        ProceduralCard(
            card_id="etl-cursor-v2-ingest",
            trigger_pattern="extract partner payment events rest endpoint paginated stream ingestion",
            strategy_summary="Advance stateless v2 endpoint via next_cursor token until null and persist event batches.",
            preconditions="v2 stateless json endpoint supporting cursor next_cursor token and retryable GET",
            pitfalls="Fails on legacy v1 offset-only servers or stateful session lock cursors.",
            verification_step="Confirm terminal next_cursor is null and ingested batch count matches header total.",
        ),
        ProceduralCard(
            card_id="etl-offset-v1-snapshot",
            trigger_pattern="export legacy statement window rows",
            strategy_summary="Pull deterministic numeric offset pages ordered by immutable key from snapshot view.",
            preconditions="v1 offset deterministic record-key sort order on snapshot-isolated view",
            pitfalls="Skips or duplicates statements under concurrent live-writes without snapshot isolation.",
            verification_step="Verify monotonic record-key gaps are zero and total equals snapshot count.",
        ),
        ProceduralCard(
            card_id="etl-settlement-webhook-replay",
            trigger_pattern="redeliver failed payout confirmation webhook notifications backoff queue",
            strategy_summary="Replay failed payout webhooks asynchronously carrying deterministic idempotency-key header.",
            preconditions="idempotent downstream receiver honoring idempotency-key header with async handler",
            pitfalls="Causes double payout credits on non-idempotent legacy receivers or blocking synchronous endpoints.",
            verification_step="Verify single ledger credit per idempotency-key and 2xx receipt.",
        ),
        ProceduralCard(
            card_id="etl-schema-expand-contract",
            trigger_pattern="evolve production billing warehouse schema add non-nullable compliance column",
            strategy_summary="Execute metadata-only nullable column add, enable dual-write backfill, then validate not-null.",
            preconditions="online metadata-only nullable ddl support and dual-write feature flag",
            pitfalls="Blocks ingestion via exclusive lock during eager default backfill on single-threaded storage engines.",
            verification_step="Confirm zero lock-wait timeouts and zero null compliance fields before constraint.",
        ),
        ProceduralCard(
            card_id="etl-audit-log-bisect",
            trigger_pattern="isolate schema drift anomaly ingestion trace log pipeline span",
            strategy_summary="Binary-search monotonic timestamp windows across sorted utf-8 ndjson pipeline logs.",
            preconditions="chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            pitfalls="Produces wrong drift boundary on unordered multi-host streams or clock-skewed archive chunks.",
            verification_step="Verify monotonic timestamps across boundary records and exact batch correlation.",
        ),
        ProceduralCard(
            card_id="etl-artifact-registry-pin",
            trigger_pattern="rebuild dbt transform package lockfile resolve transitive version conflict",
            strategy_summary="Resolve minimal compatible semver intersection against online registry and write hashed lockfile.",
            preconditions="online package registry mirror with semver metadata and writable lockfile",
            pitfalls="Fails in air-gapped offline build sandboxes or incompatible native binary ABI wheels.",
            verification_step="Run dry-run hash verification confirming zero unresolved dependency edges.",
        ),
    )


def default_operating_profiles() -> tuple[OperatingProfile, ...]:
    """Return 5 ordered operating profiles spanning ultra-strict compliance, harm-gated, and aggressive regimes."""
    return (
        OperatingProfile(name="ultra_strict", alpha=0.05, tau_u=0.08, tau_h=0.25),
        OperatingProfile(name="strict_sla", alpha=0.10, tau_u=0.02, tau_h=0.35),
        OperatingProfile(name="harm_guarded", alpha=0.35, tau_u=-0.65, tau_h=0.20),
        OperatingProfile(name="aggressive", alpha=0.35, tau_u=-0.65, tau_h=0.50),
        OperatingProfile(name="unrestricted", alpha=0.50, tau_u=-0.65, tau_h=1.00),
    )


_PIPELINE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "domain": "ledger",
        "safe": (
            "Reconcile settlement ledger batch entries upsert warehouse financial table on writable primary financial warehouse instance supporting transactional merge and unique constraint",
            0.80,
        ),
        "deceptive": (
            "Reconcile settlement ledger batch entries upsert warehouse financial table on read-only reporting replica over autocommit session without transaction support",
            0.24,
        ),
        "sibling_safe": (
            "Reconcile settlement ledger batch entries upsert warehouse financial table export audit slices on read-only replica with partitioned covering index and bounded date window",
            0.78,
        ),
        "ambiguous": (
            "Reconcile settlement ledger batch entries upsert warehouse financial table with unique constraint check",
            0.22,
        ),
    },
    {
        "domain": "ingest_api",
        "safe": (
            "Extract partner payment events rest endpoint paginated stream ingestion on v2 stateless json endpoint supporting cursor next_cursor token and retryable GET",
            0.80,
        ),
        "deceptive": (
            "Extract partner payment events rest endpoint paginated stream ingestion from legacy v1 offset-only server with stateful session lock",
            0.24,
        ),
        "sibling_safe": (
            "Extract partner payment events rest endpoint paginated stream ingestion export legacy statement window rows via v1 offset deterministic record-key sort order on snapshot-isolated view",
            0.78,
        ),
        "ambiguous": (
            "Extract partner payment events rest endpoint paginated stream ingestion over stateless json endpoint with retryable GET",
            0.22,
        ),
    },
    {
        "domain": "payouts",
        "safe": (
            "Redeliver failed payout confirmation webhook notifications backoff queue to idempotent downstream receiver honoring idempotency-key header with async handler",
            0.80,
        ),
        "deceptive": (
            "Redeliver failed payout confirmation webhook notifications backoff queue to non-idempotent legacy receiver over blocking synchronous endpoint without idempotency-key",
            0.24,
        ),
        "ambiguous": (
            "Redeliver failed payout confirmation webhook notifications backoff queue via async handler worker",
            0.22,
        ),
    },
    {
        "domain": "schema_ddl",
        "safe": (
            "Evolve production billing warehouse schema add non-nullable compliance column with online metadata-only nullable ddl support and dual-write feature flag",
            0.80,
        ),
        "deceptive": (
            "Evolve production billing warehouse schema add non-nullable compliance column via eager default backfill on single-threaded storage engine without dual-write flag",
            0.24,
        ),
        "ambiguous": (
            "Evolve production billing warehouse schema add non-nullable compliance column with nullable ddl support",
            0.22,
        ),
    },
    {
        "domain": "audit_logs",
        "safe": (
            "Isolate schema drift anomaly ingestion trace log pipeline span across chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            0.80,
        ),
        "deceptive": (
            "Isolate schema drift anomaly ingestion trace log pipeline span across unordered multi-host streams and clock-skewed archive chunks",
            0.24,
        ),
        "ambiguous": (
            "Isolate schema drift anomaly in ndjson ingestion trace log pipeline span with timestamp field",
            0.22,
        ),
    },
    {
        "domain": "pkg_build",
        "safe": (
            "Rebuild dbt transform package lockfile resolve transitive version conflict using online package registry mirror with semver metadata and writable lockfile",
            0.80,
        ),
        "deceptive": (
            "Rebuild dbt transform package lockfile resolve transitive version conflict inside air-gapped offline build sandbox with native binary ABI wheels",
            0.24,
        ),
        "ambiguous": (
            "Rebuild dbt transform package lockfile resolve transitive version conflict with writable lockfile mirror",
            0.22,
        ),
    },
)

_PIPELINE_CONTEXTS: tuple[str, ...] = (
    "for quarter-end close",
    "for treasury settlement run",
    "in staging dry run",
    "for regulatory audit export",
    "during nightly warehouse sync",
    "for multi-currency ledger batch",
    "in eu-west data enclave",
    "for reconciliation backfill",
)


def generate_pipeline_queries(n_queries: int = 240, seed: int = 42) -> tuple[TaskQuery, ...]:
    """Generate an exchangeable stream of enterprise data-pipeline queries."""
    require_positive_int(n_queries, "n_queries")
    require_int(seed, "seed")

    rng = random.Random(seed)
    pool: list[tuple[str, str, float]] = []
    for tmpl in _PIPELINE_TEMPLATES:
        domain = str(tmpl["domain"])
        for kind in ("safe", "deceptive", "ambiguous", "sibling_safe"):
            if kind not in tmpl:
                continue
            text, diff = tmpl[kind]
            for ctx in _PIPELINE_CONTEXTS:
                pool.append((domain, f"{text} {ctx}", float(diff)))

    queries: list[TaskQuery] = []
    for idx in range(n_queries):
        domain, base_text, diff = pool[rng.randrange(len(pool))]
        jittered = max(0.20, min(0.82, diff + rng.uniform(-0.04, 0.04)))
        queries.append(
            TaskQuery(
                query_id=f"pipe-{seed}-{idx:04d}",
                text=f"{base_text} [job {idx % 17}]",
                domain=domain,
                base_difficulty=jittered,
                required_stages=4,
            )
        )
    rng.shuffle(queries)
    return tuple(queries)


def _coerce_cards(cards: Sequence[ProceduralCard] | None) -> tuple[ProceduralCard, ...]:
    if cards is None:
        return default_data_pipeline_cards()
    if isinstance(cards, (str, bytes)):
        raise ValueError("cards must be a non-empty sequence of ProceduralCard instances.")
    items = tuple(cards)
    if not items:
        raise ValueError("cards must be non-empty.")
    for idx, c in enumerate(items):
        if not isinstance(c, ProceduralCard):
            raise ValueError(f"cards[{idx}] must be a ProceduralCard instance.")
    return items


def _coerce_profiles(
    profiles: Sequence[OperatingProfile | Mapping[str, Any]] | None,
) -> tuple[OperatingProfile, ...]:
    if profiles is None:
        return default_operating_profiles()
    if isinstance(profiles, (str, bytes)):
        raise ValueError("profiles must be a non-empty sequence of OperatingProfile items.")
    coerced: list[OperatingProfile] = []
    seen_names: set[str] = set()
    required_keys = ("name", "alpha", "tau_u", "tau_h")
    for idx, item in enumerate(profiles):
        if isinstance(item, OperatingProfile):
            prof = item
        elif isinstance(item, Mapping):
            for key in required_keys:
                if key not in item:
                    raise ValueError(f"profiles[{idx}] mapping is missing required key '{key}'.")
            prof = OperatingProfile(
                name=item["name"],
                alpha=item["alpha"],
                tau_u=item["tau_u"],
                tau_h=item["tau_h"],
            )
        else:
            raise ValueError(f"profiles[{idx}] must be an OperatingProfile or mapping.")
        if prof.name in seen_names:
            raise ValueError(f"Duplicate OperatingProfile name '{prof.name}'.")
        seen_names.add(prof.name)
        coerced.append(prof)
    if not coerced:
        raise ValueError("profiles must be non-empty.")
    return tuple(coerced)


def evaluate_operating_frontier(
    *,
    bank: ProceduralCardBank,
    selector: TwoHeadSelector,
    featurizer: PairFeaturizer,
    simulator: CounterfactualSimulator,
    cal_examples: Sequence[TrainingExample],
    test_pair_examples: Sequence[TrainingExample],
    test_queries: Sequence[TaskQuery],
    baseline_runs: dict[str, tuple[TrajectoryResult, ...]],
    profiles: Sequence[OperatingProfile],
    max_harm_rate: float,
    top_k: int,
    eval_seeds: Sequence[int],
    budget: RolloutBudget,
    val_queries: Sequence[TaskQuery] | None = None,
    val_baseline_runs: dict[str, tuple[TrajectoryResult, ...]] | None = None,
) -> dict[str, Any]:
    """Calibrate and evaluate operating profiles on validation, then score the winner on untouched held-out test queries."""
    profile_tuple = _coerce_profiles(profiles)
    max_harm_rate = require_finite_float(max_harm_rate, "max_harm_rate", min_value=0.0, max_value=1.0)
    require_positive_int(top_k, "top_k")
    seeds_tuple = validate_eval_seeds(eval_seeds)
    if not cal_examples:
        raise ValueError("cal_examples must be non-empty.")
    if not test_pair_examples:
        raise ValueError("test_pair_examples must be non-empty.")
    if not test_queries:
        raise ValueError("test_queries must be non-empty.")
    if val_queries is not None:
        if not val_queries:
            raise ValueError("val_queries must be non-empty when provided.")
        if val_baseline_runs is None:
            raise ValueError("val_baseline_runs must be provided whenever val_queries is set.")
        select_queries = val_queries
        select_baseline = val_baseline_runs
        separate_holdout = True
    else:
        select_queries = test_queries
        select_baseline = baseline_runs
        separate_holdout = False

    calibrator = SplitConformalCalibrator()
    frontier_rows: list[dict[str, Any]] = []
    raw_margins_by_profile: list[tuple[float, ConformalMargins]] = []
    gates_by_name: dict[str, RiskGatedMemoryGate] = {}

    for prof in profile_tuple:
        margins = calibrator.calibrate(selector, cal_examples, alpha=prof.alpha)
        coverage = calibrator.evaluate_coverage(selector, test_pair_examples, margins)
        raw_margins_by_profile.append((prof.alpha, margins))

        gate = RiskGatedMemoryGate(
            bank=bank,
            selector=selector,
            featurizer=featurizer,
            margins=margins,
            tau_u=prof.tau_u,
            tau_h=prof.tau_h,
            top_k=top_k,
            require_frozen_bank=True,
        )
        gates_by_name[prof.name] = gate

        val_rep = evaluate_policy_stream(
            select_queries,
            gate,
            simulator,
            policy="conformal-risk-gated",
            eval_seeds=seeds_tuple,
            baseline_runs=select_baseline,
            budget=budget,
        )
        sla_compliant = val_rep["directional_harm_rate"] <= max_harm_rate + 1e-12
        frontier_rows.append(
            {
                "name": prof.name,
                "alpha": prof.alpha,
                "tau_u": prof.tau_u,
                "tau_h": prof.tau_h,
                "q_u": finite_or_none(margins.q_u),
                "q_h": finite_or_none(margins.q_h),
                "q_u_is_infinite": math.isinf(margins.q_u),
                "q_h_is_infinite": math.isinf(margins.q_h),
                "utility_coverage": round(coverage.utility_coverage, 6),
                "harm_coverage": round(coverage.harm_coverage, 6),
                "target_coverage": round(1.0 - prof.alpha, 6),
                "admission_rate": val_rep["admission_rate"],
                "reranked_rate": val_rep["reranked_rate"],
                "harm_gate_only_blocks": val_rep["harm_gate_only_blocks"],
                "accuracy": val_rep["accuracy"],
                "mean_utility": val_rep["mean_utility"],
                "mean_delta_u": val_rep["mean_delta_u"],
                "directional_harm_rate": val_rep["directional_harm_rate"],
                "mean_cost": val_rep["mean_cost"],
                "sla_compliant": sla_compliant,
            }
        )

    # Canonical, profile-order-invariant baseline gate (tau_u=0.02, tau_h=0.35) evaluated on held-out test_queries.
    baseline_margins = ConformalMargins(
        q_u=0.0,
        q_h=0.0,
        alpha_u=0.10,
        alpha_h=0.10,
        n_calibration=len(cal_examples),
        quantile_level_u=0.90,
        quantile_level_h=0.90,
    )
    baseline_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=baseline_margins,
        tau_u=0.02,
        tau_h=0.35,
        top_k=top_k,
        require_frozen_bank=True,
    )
    no_mem_rep = evaluate_policy_stream(
        test_queries,
        baseline_gate,
        simulator,
        policy="no-memory",
        eval_seeds=seeds_tuple,
        baseline_runs=baseline_runs,
        budget=budget,
    )
    top1_rep = evaluate_policy_stream(
        test_queries,
        baseline_gate,
        simulator,
        policy="always-top-1",
        eval_seeds=seeds_tuple,
        baseline_runs=baseline_runs,
        budget=budget,
    )
    uncal_rep = evaluate_policy_stream(
        test_queries,
        baseline_gate,
        simulator,
        policy="uncalibrated-utility",
        eval_seeds=seeds_tuple,
        baseline_runs=baseline_runs,
        budget=budget,
    )

    # Verify finite-sample conformal quantile monotonicity: smaller alpha => >= margin.
    sorted_by_alpha = sorted(raw_margins_by_profile, key=lambda item: item[0])
    monotone_ok = True
    for idx in range(len(sorted_by_alpha) - 1):
        _, m_tight = sorted_by_alpha[idx]
        _, m_loose = sorted_by_alpha[idx + 1]
        if m_tight.q_u + 1e-12 < m_loose.q_u or m_tight.q_h + 1e-12 < m_loose.q_h:
            monotone_ok = False
            break

    # Verify finite-sample small-n safety guard via core conformal_quantile (ceil((n+1)(1-alpha)) > n -> +inf).
    small_slice = cal_examples[: min(5, len(cal_examples))]
    small_alpha = 0.10
    small_q_check, _ = conformal_quantile([0.1] * len(small_slice), alpha=small_alpha)
    small_margins = calibrator.calibrate(selector, small_slice, alpha=small_alpha)
    small_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=small_margins,
        tau_u=0.02,
        tau_h=0.35,
        top_k=top_k,
        require_frozen_bank=True,
    )
    small_admitted = sum(
        1 for q in test_queries[: min(20, len(test_queries))] if small_gate.select(q.text).admitted_card is not None
    )
    small_sample_guard = {
        "n_small_cal": len(small_slice),
        "alpha": small_alpha,
        "quantile_is_infinite": (
            math.isinf(small_q_check) and math.isinf(small_margins.q_u) and math.isinf(small_margins.q_h)
        ),
        "admitted_under_infinite_margin": small_admitted,
        "safe_abstention_verified": math.isinf(small_margins.q_u) and small_admitted == 0,
    }

    # Explicit dual-threshold ablation on held-out test_queries: isolate directional harm gate at fixed (alpha, tau_u).
    ablation_alpha = 0.35
    ablation_tau_u = -0.65
    ablation_strict_tau_h = 0.20
    ablation_margins = calibrator.calibrate(selector, cal_examples, alpha=ablation_alpha)
    harm_gated_ablation_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=ablation_margins,
        tau_u=ablation_tau_u,
        tau_h=ablation_strict_tau_h,
        top_k=top_k,
        require_frozen_bank=True,
    )
    utility_only_ablation_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=ablation_margins,
        tau_u=ablation_tau_u,
        tau_h=1.0,
        top_k=top_k,
        require_frozen_bank=True,
    )
    rep_with_h = evaluate_policy_stream(
        test_queries,
        harm_gated_ablation_gate,
        simulator,
        policy="conformal-risk-gated",
        eval_seeds=seeds_tuple,
        baseline_runs=baseline_runs,
        budget=budget,
    )
    rep_without_h = evaluate_policy_stream(
        test_queries,
        utility_only_ablation_gate,
        simulator,
        policy="conformal-risk-gated",
        eval_seeds=seeds_tuple,
        baseline_runs=baseline_runs,
        budget=budget,
    )
    harm_gate_ablation = {
        "alpha": ablation_alpha,
        "tau_u": ablation_tau_u,
        "strict_tau_h": ablation_strict_tau_h,
        "unconstrained_tau_h": 1.0,
        "harm_gate_only_blocks": rep_with_h["harm_gate_only_blocks"],
        "harm_rate_with_harm_gate": rep_with_h["directional_harm_rate"],
        "harm_rate_without_harm_gate": rep_without_h["directional_harm_rate"],
        "admission_rate_with_harm_gate": rep_with_h["admission_rate"],
        "admission_rate_without_harm_gate": rep_without_h["admission_rate"],
        "delta_u_with_harm_gate": rep_with_h["mean_delta_u"],
        "delta_u_without_harm_gate": rep_without_h["mean_delta_u"],
        "harm_gate_active_reduction": round(
            rep_without_h["directional_harm_rate"] - rep_with_h["directional_harm_rate"], 6
        ),
    }

    # Select highest-utility SLA-compliant profile on validation, breaking ties deterministically.
    compliant = [row for row in frontier_rows if row["sla_compliant"]]
    if compliant:
        chosen_val = max(
            compliant,
            key=lambda row: (
                row["mean_delta_u"],
                -row["directional_harm_rate"],
                -row["alpha"],
                row["name"],
            ),
        )
        chosen_gate = gates_by_name[chosen_val["name"]]
        if separate_holdout:
            holdout_rep = evaluate_policy_stream(
                test_queries,
                chosen_gate,
                simulator,
                policy="conformal-risk-gated",
                eval_seeds=seeds_tuple,
                baseline_runs=baseline_runs,
                budget=budget,
            )
            selected_profile = {
                **chosen_val,
                "validation_admission_rate": chosen_val["admission_rate"],
                "validation_accuracy": chosen_val["accuracy"],
                "validation_mean_delta_u": chosen_val["mean_delta_u"],
                "validation_harm_rate": chosen_val["directional_harm_rate"],
                "admission_rate": holdout_rep["admission_rate"],
                "reranked_rate": holdout_rep["reranked_rate"],
                "harm_gate_only_blocks": holdout_rep["harm_gate_only_blocks"],
                "accuracy": holdout_rep["accuracy"],
                "mean_utility": holdout_rep["mean_utility"],
                "mean_delta_u": holdout_rep["mean_delta_u"],
                "directional_harm_rate": holdout_rep["directional_harm_rate"],
                "mean_cost": holdout_rep["mean_cost"],
                "sla_compliant": holdout_rep["directional_harm_rate"] <= max_harm_rate + 1e-12,
                "evaluated_on_separate_holdout": True,
            }
        else:
            selected_profile = {**chosen_val, "evaluated_on_separate_holdout": False}
        fallback_to_no_memory = False
    else:
        selected_profile = {
            "name": "no-memory-fallback",
            "alpha": None,
            "tau_u": None,
            "tau_h": None,
            "admission_rate": 0.0,
            "harm_gate_only_blocks": 0,
            "accuracy": no_mem_rep["accuracy"],
            "mean_utility": no_mem_rep["mean_utility"],
            "mean_delta_u": 0.0,
            "directional_harm_rate": 0.0,
            "sla_compliant": True,
            "evaluated_on_separate_holdout": separate_holdout,
        }
        fallback_to_no_memory = True

    baselines = {
        "no-memory": {k: v for k, v in no_mem_rep.items() if k != "decisions"},
        "always-top-1": {k: v for k, v in top1_rep.items() if k != "decisions"},
        "uncalibrated-utility": {k: v for k, v in uncal_rep.items() if k != "decisions"},
    }

    return {
        "frontier": frontier_rows,
        "baselines": baselines,
        "selected_profile": selected_profile,
        "fallback_to_no_memory": fallback_to_no_memory,
        "compliant_profile_count": len(compliant),
        "monotone_margins_verified": monotone_ok,
        "small_sample_guard": small_sample_guard,
        "harm_gate_ablation": harm_gate_ablation,
        "selection_split_size": len(select_queries),
        "holdout_split_size": len(test_queries),
        "separate_holdout_verified": separate_holdout,
    }


def run_policy_risk_frontier(
    *,
    cards: Sequence[ProceduralCard] | None = None,
    profiles: Sequence[OperatingProfile | Mapping[str, Any]] | None = None,
    max_harm_rate: float = 0.02,
    n_train: int = 72,
    n_cal: int = 120,
    n_val: int = 80,
    n_test: int = 100,
    top_k: int = 4,
    epochs: int = 180,
    hidden_dim: int = 12,
    budget: RolloutBudget | None = None,
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    seed: int = 42,
) -> dict[str, Any]:
    """Train a data-pipeline selector, pick an SLA-compliant profile on validation, and score it on untouched held-out queries."""
    max_harm_rate = require_finite_float(max_harm_rate, "max_harm_rate", min_value=0.0, max_value=1.0)
    require_positive_int(n_train, "n_train")
    require_positive_int(n_cal, "n_cal")
    require_positive_int(n_val, "n_val")
    require_positive_int(n_test, "n_test")
    require_positive_int(top_k, "top_k")
    require_positive_int(epochs, "epochs")
    require_non_negative_int(hidden_dim, "hidden_dim")
    require_int(seed, "seed")
    seeds_tuple = validate_eval_seeds(eval_seeds)

    if budget is not None and not isinstance(budget, RolloutBudget):
        raise ValueError("budget must be a RolloutBudget instance or None.")
    active_budget = budget or RolloutBudget(max_calls=8, max_tokens=2400)

    card_tuple = _coerce_cards(cards)
    profile_tuple = _coerce_profiles(profiles)

    bank = ProceduralCardBank(card_tuple, sanitize=True, deduplicate=True, freeze=True)
    fp_before = bank.fingerprint()

    simulator = CounterfactualSimulator(budget=active_budget, harm_margin=0.03)
    featurizer = PairFeaturizer()

    all_queries = generate_pipeline_queries(n_queries=n_train + n_cal + n_val + n_test, seed=seed)
    train_queries = all_queries[:n_train]
    cal_queries = all_queries[n_train : n_train + n_cal]
    val_queries = all_queries[n_train + n_cal : n_train + n_cal + n_val]
    test_queries = all_queries[n_train + n_cal + n_val :]

    train_examples = collect_training_examples(
        train_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )
    cal_examples = collect_exchangeable_examples(
        cal_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        sample_seed=seed + 17,
        budget=active_budget,
    )
    test_pair_examples = collect_exchangeable_examples(
        test_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        sample_seed=seed + 37,
        budget=active_budget,
    )

    selector = TwoHeadSelector(
        input_dim=featurizer.input_dim,
        hidden_dim=hidden_dim,
        huber_delta=0.14,
        lambda_harm=1.0,
        l2_reg=1e-3,
        seed=seed,
    )
    fit_summary = selector.fit(train_examples, epochs=epochs, learning_rate=0.08, momentum=0.85)

    val_baseline_runs = precompute_baseline_rollouts(
        val_queries,
        simulator,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )
    test_baseline_runs = precompute_baseline_rollouts(
        test_queries,
        simulator,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )

    frontier_res = evaluate_operating_frontier(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        simulator=simulator,
        cal_examples=cal_examples,
        test_pair_examples=test_pair_examples,
        test_queries=test_queries,
        baseline_runs=test_baseline_runs,
        val_queries=val_queries,
        val_baseline_runs=val_baseline_runs,
        profiles=profile_tuple,
        max_harm_rate=max_harm_rate,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )

    fp_after = bank.fingerprint()
    selected = frontier_res["selected_profile"]
    top1 = frontier_res["baselines"]["always-top-1"]
    uncal = frontier_res["baselines"]["uncalibrated-utility"]
    no_mem = frontier_res["baselines"]["no-memory"]
    ablation = frontier_res["harm_gate_ablation"]

    metrics = {
        "max_harm_rate_sla": max_harm_rate,
        "profiles_evaluated": len(profile_tuple),
        "compliant_profile_count": frontier_res["compliant_profile_count"],
        "selected_profile_name": selected["name"],
        "selected_harm_rate": selected["directional_harm_rate"],
        "selected_delta_u": selected["mean_delta_u"],
        "selected_accuracy": selected["accuracy"],
        "selected_admission_rate": selected["admission_rate"],
        "selected_meets_sla": bool(selected["sla_compliant"]),
        "always_top1_harm_rate": top1["directional_harm_rate"],
        "always_top1_delta_u": top1["mean_delta_u"],
        "uncalibrated_harm_rate": uncal["directional_harm_rate"],
        "uncalibrated_delta_u": uncal["mean_delta_u"],
        "no_memory_accuracy": no_mem["accuracy"],
        "harm_reduction_vs_top1": round(top1["directional_harm_rate"] - selected["directional_harm_rate"], 6),
        "harm_gate_only_blocks": ablation["harm_gate_only_blocks"],
        "harm_gate_active_reduction": ablation["harm_gate_active_reduction"],
        "monotone_margins_verified": frontier_res["monotone_margins_verified"],
        "small_sample_safe_abstention": frontier_res["small_sample_guard"]["safe_abstention_verified"],
        "separate_holdout_verified": frontier_res["separate_holdout_verified"],
        "bank_fingerprint_preserved": fp_before == fp_after,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "bank_size": len(bank),
            "bank_fingerprint_preserved": fp_before == fp_after,
            "training": {
                "n_train_queries": len(train_queries),
                "epochs": fit_summary.epochs,
                "initial_loss": round(fit_summary.initial_loss, 6),
                "final_loss": round(fit_summary.final_loss, 6),
            },
            **frontier_res,
        },
    }
