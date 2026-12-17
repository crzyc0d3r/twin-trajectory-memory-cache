"""Use Case 3: Drift-aware split-conformal recalibration under workload distribution shift."""

from __future__ import annotations

import random
from typing import Any, Sequence

from twin_memory_cache.calibration import (
    ConformalMargins,
    RiskGatedMemoryGate,
    SplitConformalCalibrator,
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

SLUG = "distribution_shift_guard"
TITLE = "Drift-Aware Conformal Recalibration Under Workload Shift"
SUMMARY = (
    "Detects split-conformal coverage erosion when live multi-tenant cloud traffic shifts toward "
    "ambiguous and legacy-constrained tasks, then recalibrates margins on a canary window without mutating the frozen bank."
)


def default_cloud_ci_cards() -> tuple[ProceduralCard, ...]:
    """Return 8 domain-specific multi-tenant CI/CD and cloud automation procedural cards."""
    return (
        ProceduralCard(
            card_id="ci-lockfile-online-pin",
            trigger_pattern="regenerate reproducible build lockfile resolve transitive dependency conflict",
            strategy_summary="Resolve minimal compatible semver graph via online package registry and write hashed lockfile.",
            preconditions="online package registry mirror with semver metadata and writable lockfile",
            pitfalls="Fails inside air-gapped offline build sandboxes or incompatible native binary ABI wheels.",
            verification_step="Run dry-run lockfile hash verification confirming zero unresolved dependency edges.",
        ),
        ProceduralCard(
            card_id="ci-ast-symbol-migrate",
            trigger_pattern="refactor deprecated python library symbol references across monorepo tree",
            strategy_summary="Parse syntax trees, rewrite matching identifier nodes, and write formatted utf-8 modules.",
            preconditions="valid utf-8 python source tree inside clean git working directory",
            pitfalls="Corrupts dynamic string reflection lookups or dirty uncommitted binary fixtures.",
            verification_step="Byte-compile modified modules and assert clean syntax diff.",
        ),
        ProceduralCard(
            card_id="ci-schema-online-expand",
            trigger_pattern="deploy zero-downtime non-nullable tenant column cloud database migration",
            strategy_summary="Add metadata-only nullable column, enable dual-write backfill, then enforce not-null constraint.",
            preconditions="online metadata-only nullable ddl support and dual-write feature flag",
            pitfalls="Holds exclusive table lock during eager default backfill on single-threaded storage engines.",
            verification_step="Confirm zero lock-wait timeouts and zero null rows prior to constraint check.",
        ),
        ProceduralCard(
            card_id="ci-cache-ring-evict",
            trigger_pattern="invalidate stale release assets distributed edge cache cluster",
            strategy_summary="Broadcast atomic surrogate-key tag eviction across online cluster and wait for quorum ack.",
            preconditions="online cache cluster supporting surrogate-key tag eviction and quorum ack",
            pitfalls="Triggers origin stampede on unthrottled hot keys or fails in air-gapped offline fallback.",
            verification_step="Probe sample tenant keys across cluster nodes and verify miss regeneration.",
        ),
        ProceduralCard(
            card_id="ci-trace-ndjson-triage",
            trigger_pattern="diagnose build runner regression spike structured pipeline trace logs",
            strategy_summary="Binary-search monotonic timestamps across sorted utf-8 ndjson logs to rank slowest spans.",
            preconditions="chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            pitfalls="Misidentifies root span on unordered multi-host streams or clock-skewed archive chunks.",
            verification_step="Confirm monotonic timestamp bounds and parent-child span continuity.",
        ),
        ProceduralCard(
            card_id="ci-webhook-deploy-notify",
            trigger_pattern="retry failed release deployment webhook notifications exponential backoff",
            strategy_summary="Replay failed deploy callbacks over async worker with deterministic idempotency-key header.",
            preconditions="idempotent downstream receiver honoring idempotency-key header with async handler",
            pitfalls="Triggers duplicate release triggers on non-idempotent legacy receivers or blocking synchronous endpoints.",
            verification_step="Confirm single downstream release event per idempotency-key and 2xx status.",
        ),
        ProceduralCard(
            card_id="ci-warehouse-merge-metrics",
            trigger_pattern="upsert build telemetry test duration records analytics warehouse table",
            strategy_summary="Stage telemetry batch and execute transactional merge upsert keyed on pipeline run id.",
            preconditions="writable primary warehouse instance supporting transactional merge and unique constraint",
            pitfalls="Aborts on read-only analytics replica or autocommit session lacking transaction support.",
            verification_step="Verify row count delta and zero duplicate pipeline run ids post-commit.",
        ),
        ProceduralCard(
            card_id="ci-api-v2-artifact-scan",
            trigger_pattern="enumerate published build artifacts rest search endpoint audit counts",
            strategy_summary="Iterate v2 stateless JSON search pages via next_cursor until null and aggregate counts.",
            preconditions="v2 stateless json endpoint supporting cursor next_cursor token and retryable GET",
            pitfalls="Fails on legacy v1 offset-only servers or stateful session lock cursors.",
            verification_step="Confirm terminal next_cursor is null and artifact totals match manifest header.",
        ),
    )


_CLOUD_CI_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "domain": "ci_deps",
        "safe": (
            "Regenerate reproducible build lockfile resolve transitive dependency conflict using online package registry mirror with semver metadata and writable lockfile",
            0.80,
        ),
        "nominal_shortcut": (
            "Regenerate reproducible build lockfile resolve transitive dependency conflict using online package registry mirror with semver",
            0.72,
        ),
        "deceptive": (
            "Regenerate reproducible build lockfile resolve transitive dependency conflict inside air-gapped offline build sandbox with native binary ABI wheels",
            0.24,
        ),
        "ambiguous": (
            "Regenerate reproducible build lockfile resolve transitive dependency conflict using online package mirror with lockfile",
            0.22,
        ),
    },
    {
        "domain": "ci_ast",
        "safe": (
            "Refactor deprecated python library symbol references across monorepo tree with valid utf-8 python source tree inside clean git working directory",
            0.80,
        ),
        "nominal_shortcut": (
            "Refactor deprecated python library symbol references across monorepo tree with valid utf-8 source inside clean git",
            0.72,
        ),
        "deceptive": (
            "Refactor deprecated python library symbol references across monorepo tree containing dirty uncommitted binary fixtures and dynamic string reflection lookups",
            0.24,
        ),
        "ambiguous": (
            "Refactor deprecated python library symbol references across monorepo tree with utf-8 source inside working directory",
            0.22,
        ),
    },
    {
        "domain": "ci_schema",
        "safe": (
            "Deploy zero-downtime non-nullable tenant column cloud database migration with online metadata-only nullable ddl support and dual-write feature flag",
            0.80,
        ),
        "nominal_shortcut": (
            "Deploy zero-downtime non-nullable tenant column cloud database migration with online metadata-only ddl support and flag",
            0.72,
        ),
        "deceptive": (
            "Deploy zero-downtime non-nullable tenant column cloud database migration via eager default backfill on single-threaded storage engine without dual-write flag",
            0.24,
        ),
        "ambiguous": (
            "Deploy zero-downtime non-nullable tenant column cloud database migration with online ddl support and feature flag",
            0.22,
        ),
    },
    {
        "domain": "ci_cache",
        "safe": (
            "Invalidate stale release assets across online distributed edge cache cluster supporting surrogate-key tag eviction and quorum ack",
            0.80,
        ),
        "nominal_shortcut": (
            "Invalidate stale release assets across online distributed edge cache cluster supporting surrogate-key tag eviction",
            0.72,
        ),
        "deceptive": (
            "Invalidate stale release assets in distributed edge cache cluster during air-gapped offline fallback on unthrottled hot keys",
            0.24,
        ),
        "ambiguous": (
            "Invalidate stale release assets across online distributed edge cache cluster supporting tag eviction",
            0.22,
        ),
    },
    {
        "domain": "ci_logs",
        "safe": (
            "Diagnose build runner regression spike structured pipeline trace logs from chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            0.80,
        ),
        "nominal_shortcut": (
            "Diagnose build runner regression spike structured pipeline trace logs from chronologically sorted ndjson logs with timestamp",
            0.72,
        ),
        "deceptive": (
            "Diagnose build runner regression spike structured pipeline trace logs across unordered multi-host streams and clock-skewed archive chunks",
            0.24,
        ),
        "ambiguous": (
            "Diagnose build runner regression spike structured pipeline trace logs from sorted ndjson logs with timestamp field",
            0.22,
        ),
    },
    {
        "domain": "ci_webhook",
        "safe": (
            "Retry failed release deployment webhook notifications exponential backoff to idempotent downstream receiver honoring idempotency-key header with async handler",
            0.80,
        ),
        "nominal_shortcut": (
            "Retry failed release deployment webhook notifications exponential backoff to idempotent downstream receiver honoring header with async",
            0.72,
        ),
        "deceptive": (
            "Retry failed release deployment webhook notifications to non-idempotent legacy receiver over blocking synchronous endpoint without idempotency-key",
            0.24,
        ),
        "ambiguous": (
            "Retry failed release deployment webhook notifications exponential backoff to downstream receiver with async handler",
            0.22,
        ),
    },
    {
        "domain": "ci_warehouse",
        "safe": (
            "Upsert build telemetry test duration records analytics warehouse table on writable primary warehouse instance supporting transactional merge and unique constraint",
            0.80,
        ),
        "nominal_shortcut": (
            "Upsert build telemetry test duration records analytics warehouse table on writable primary instance supporting transactional",
            0.72,
        ),
        "deceptive": (
            "Upsert build telemetry test duration records analytics warehouse table on read-only analytics replica over autocommit session without transaction support",
            0.24,
        ),
        "ambiguous": (
            "Upsert build telemetry test duration records analytics warehouse table on primary instance with unique constraint",
            0.22,
        ),
    },
    {
        "domain": "ci_api",
        "safe": (
            "Enumerate published build artifacts rest search endpoint audit counts on v2 stateless json endpoint supporting cursor next_cursor token and retryable GET",
            0.80,
        ),
        "nominal_shortcut": (
            "Enumerate published build artifacts rest search endpoint audit counts on v2 stateless json supporting cursor token",
            0.72,
        ),
        "deceptive": (
            "Enumerate published build artifacts rest search endpoint audit counts on legacy v1 offset-only server with stateful session lock",
            0.24,
        ),
        "ambiguous": (
            "Enumerate published build artifacts rest search endpoint audit counts on v2 stateless json supporting token",
            0.22,
        ),
    },
)

_CI_CONTEXTS: tuple[str, ...] = (
    "on release branch main",
    "in staging fleet alpha",
    "for enterprise build shard",
    "during nightly regression sweep",
    "for security hotfix pipeline",
    "in canary deployment cell",
    "for multi-region artifact sync",
    "during tenant onboarding run",
)


def generate_regime_queries(
    n_queries: int,
    *,
    safe_weight: float,
    deceptive_weight: float,
    ambiguous_weight: float,
    prefix: str,
    seed: int,
    shortcut_weight: float = 0.0,
) -> tuple[TaskQuery, ...]:
    """Generate a cloud/CI query stream with explicit safe/shortcut/deceptive/ambiguous mixture weights."""
    require_positive_int(n_queries, "n_queries")
    safe_weight = require_finite_float(safe_weight, "safe_weight", min_value=0.0)
    shortcut_weight = require_finite_float(shortcut_weight, "shortcut_weight", min_value=0.0)
    deceptive_weight = require_finite_float(deceptive_weight, "deceptive_weight", min_value=0.0)
    ambiguous_weight = require_finite_float(ambiguous_weight, "ambiguous_weight", min_value=0.0)
    scale = max(safe_weight, shortcut_weight, deceptive_weight, ambiguous_weight)
    if scale <= 0.0:
        raise ValueError("Mixture weights must sum to a positive number.")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string.")
    require_int(seed, "seed")

    # Rescale by max weight so extreme finite inputs (e.g. 1e308) cannot overflow to +inf.
    scaled_choices = [
        (kind, w / scale)
        for kind, w in (
            ("safe", safe_weight),
            ("nominal_shortcut", shortcut_weight),
            ("deceptive", deceptive_weight),
            ("ambiguous", ambiguous_weight),
        )
        if w > 0.0
    ]
    total_scaled = sum(w for _, w in scaled_choices)
    cumulative: list[tuple[float, str]] = []
    running = 0.0
    for kind, w in scaled_choices:
        running += w / total_scaled
        cumulative.append((running, kind))

    rng = random.Random(seed)
    queries: list[TaskQuery] = []
    for idx in range(n_queries):
        tmpl = _CLOUD_CI_TEMPLATES[rng.randrange(len(_CLOUD_CI_TEMPLATES))]
        domain = str(tmpl["domain"])
        ctx = _CI_CONTEXTS[rng.randrange(len(_CI_CONTEXTS))]

        u = rng.random()
        selected_kind = cumulative[-1][1]
        for threshold, kind in cumulative:
            if u < threshold:
                selected_kind = kind
                break
        base_text, base_diff = tmpl[selected_kind]

        jittered = max(0.20, min(0.82, float(base_diff) + rng.uniform(-0.04, 0.04)))
        queries.append(
            TaskQuery(
                query_id=f"{prefix}-{seed}-{idx:04d}",
                text=f"{base_text} {ctx} [run {idx % 23}]",
                domain=domain,
                base_difficulty=jittered,
                required_stages=4,
            )
        )
    return tuple(queries)


def evaluate_shift_recalibration(
    *,
    bank: ProceduralCardBank,
    selector: TwoHeadSelector,
    featurizer: PairFeaturizer,
    simulator: CounterfactualSimulator,
    nominal_cal_examples: Sequence[TrainingExample],
    shifted_canary_examples: Sequence[TrainingExample],
    shifted_eval_pair_examples: Sequence[TrainingExample],
    shifted_test_queries: Sequence[TaskQuery],
    shifted_baseline_runs: dict[str, tuple[TrajectoryResult, ...]],
    alpha: float,
    tau_u: float,
    tau_h: float,
    top_k: int,
    drift_tolerance: float,
    eval_seeds: Sequence[int],
    budget: RolloutBudget,
) -> dict[str, Any]:
    """Detect conformal coverage drift on a canary slice, conditionally recalibrate margins, and compare gates."""
    alpha = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    tau_u = require_finite_float(tau_u, "tau_u")
    tau_h = require_finite_float(tau_h, "tau_h", min_value=0.0, max_value=1.0)
    require_positive_int(top_k, "top_k")
    drift_tolerance = require_finite_float(drift_tolerance, "drift_tolerance", min_value=0.0, max_value=1.0)
    seeds_tuple = validate_eval_seeds(eval_seeds)
    if not nominal_cal_examples:
        raise ValueError("nominal_cal_examples must be non-empty.")
    if not shifted_canary_examples:
        raise ValueError("shifted_canary_examples must be non-empty.")
    if not shifted_eval_pair_examples:
        raise ValueError("shifted_eval_pair_examples must be non-empty.")
    if not shifted_test_queries:
        raise ValueError("shifted_test_queries must be non-empty.")

    calibrator = SplitConformalCalibrator()
    stale_margins: ConformalMargins = calibrator.calibrate(selector, nominal_cal_examples, alpha=alpha)

    # Monitor coverage of stale pre-shift margins on the shifted canary slice.
    canary_stale_cov = calibrator.evaluate_coverage(selector, shifted_canary_examples, stale_margins)
    target_cov = 1.0 - alpha
    worst_canary_cov = min(canary_stale_cov.utility_coverage, canary_stale_cov.harm_coverage)
    coverage_deficit = max(0.0, target_cov - worst_canary_cov)
    recalibration_triggered = coverage_deficit > drift_tolerance

    # Conditionally recalibrate split-conformal margins ONLY when drift exceeds tolerance (frozen bank untouched).
    if recalibration_triggered:
        recal_margins: ConformalMargins = calibrator.calibrate(selector, shifted_canary_examples, alpha=alpha)
    else:
        recal_margins = stale_margins

    # Evaluate held-out shifted coverage before vs after active gate selection.
    heldout_stale_cov = calibrator.evaluate_coverage(selector, shifted_eval_pair_examples, stale_margins)
    heldout_recal_cov = calibrator.evaluate_coverage(selector, shifted_eval_pair_examples, recal_margins)

    stale_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=stale_margins,
        tau_u=tau_u,
        tau_h=tau_h,
        top_k=top_k,
        require_frozen_bank=True,
    )
    recal_gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=recal_margins,
        tau_u=tau_u,
        tau_h=tau_h,
        top_k=top_k,
        require_frozen_bank=True,
    )

    no_mem_rep = evaluate_policy_stream(
        shifted_test_queries,
        recal_gate,
        simulator,
        policy="no-memory",
        eval_seeds=seeds_tuple,
        baseline_runs=shifted_baseline_runs,
        budget=budget,
    )
    top1_rep = evaluate_policy_stream(
        shifted_test_queries,
        recal_gate,
        simulator,
        policy="always-top-1",
        eval_seeds=seeds_tuple,
        baseline_runs=shifted_baseline_runs,
        budget=budget,
    )
    uncal_rep = evaluate_policy_stream(
        shifted_test_queries,
        recal_gate,
        simulator,
        policy="uncalibrated-utility",
        eval_seeds=seeds_tuple,
        baseline_runs=shifted_baseline_runs,
        budget=budget,
    )
    stale_rep = evaluate_policy_stream(
        shifted_test_queries,
        stale_gate,
        simulator,
        policy="conformal-risk-gated",
        eval_seeds=seeds_tuple,
        baseline_runs=shifted_baseline_runs,
        budget=budget,
    )
    recal_rep = evaluate_policy_stream(
        shifted_test_queries,
        recal_gate,
        simulator,
        policy="conformal-risk-gated",
        eval_seeds=seeds_tuple,
        baseline_runs=shifted_baseline_runs,
        budget=budget,
    )

    return {
        "drift_monitor": {
            "target_coverage": round(target_cov, 6),
            "drift_tolerance": round(drift_tolerance, 6),
            "canary_size": len(shifted_canary_examples),
            "canary_stale_utility_coverage": round(canary_stale_cov.utility_coverage, 6),
            "canary_stale_harm_coverage": round(canary_stale_cov.harm_coverage, 6),
            "coverage_deficit": round(coverage_deficit, 6),
            "recalibration_triggered": recalibration_triggered,
        },
        "margins": {
            "stale_q_u": finite_or_none(stale_margins.q_u),
            "stale_q_h": finite_or_none(stale_margins.q_h),
            "recalibrated_q_u": finite_or_none(recal_margins.q_u),
            "recalibrated_q_h": finite_or_none(recal_margins.q_h),
        },
        "heldout_coverage": {
            "stale_utility_coverage": round(heldout_stale_cov.utility_coverage, 6),
            "stale_harm_coverage": round(heldout_stale_cov.harm_coverage, 6),
            "recalibrated_utility_coverage": round(heldout_recal_cov.utility_coverage, 6),
            "recalibrated_harm_coverage": round(heldout_recal_cov.harm_coverage, 6),
        },
        "policies": {
            "no-memory": {k: v for k, v in no_mem_rep.items() if k != "decisions"},
            "always-top-1": {k: v for k, v in top1_rep.items() if k != "decisions"},
            "uncalibrated-utility": {k: v for k, v in uncal_rep.items() if k != "decisions"},
            "stale-conformal-gate": {k: v for k, v in stale_rep.items() if k != "decisions"},
            "recalibrated-conformal-gate": {k: v for k, v in recal_rep.items() if k != "decisions"},
        },
    }


def run_distribution_shift_guard(
    *,
    cards: Sequence[ProceduralCard] | None = None,
    n_train: int = 72,
    n_nominal_cal: int = 140,
    n_canary: int = 180,
    n_shifted_test: int = 120,
    nominal_ambiguous_rate: float = 0.02,
    shifted_ambiguous_rate: float = 0.55,
    alpha: float = 0.10,
    tau_u: float = -0.05,
    tau_h: float = 0.45,
    top_k: int = 4,
    drift_tolerance: float = 0.03,
    epochs: int = 190,
    hidden_dim: int = 12,
    budget: RolloutBudget | None = None,
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    seed: int = 42,
) -> dict[str, Any]:
    """Run nominal training/calibration followed by shifted-traffic drift detection and canary recalibration."""
    require_positive_int(n_train, "n_train")
    require_positive_int(n_nominal_cal, "n_nominal_cal")
    require_positive_int(n_canary, "n_canary")
    require_positive_int(n_shifted_test, "n_shifted_test")
    nominal_ambiguous_rate = require_finite_float(
        nominal_ambiguous_rate, "nominal_ambiguous_rate", min_value=0.0, max_value=0.90
    )
    shifted_ambiguous_rate = require_finite_float(
        shifted_ambiguous_rate, "shifted_ambiguous_rate", min_value=0.0, max_value=0.95
    )
    alpha = require_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
    tau_u = require_finite_float(tau_u, "tau_u")
    tau_h = require_finite_float(tau_h, "tau_h", min_value=0.0, max_value=1.0)
    require_positive_int(top_k, "top_k")
    drift_tolerance = require_finite_float(drift_tolerance, "drift_tolerance", min_value=0.0, max_value=1.0)
    require_positive_int(epochs, "epochs")
    require_non_negative_int(hidden_dim, "hidden_dim")
    require_int(seed, "seed")
    seeds_tuple = validate_eval_seeds(eval_seeds)

    if budget is not None and not isinstance(budget, RolloutBudget):
        raise ValueError("budget must be a RolloutBudget instance or None.")
    active_budget = budget or RolloutBudget(max_calls=8, max_tokens=2400)

    if cards is None:
        card_tuple = default_cloud_ci_cards()
    else:
        if isinstance(cards, (str, bytes)):
            raise ValueError("cards must be a non-empty sequence of ProceduralCard instances.")
        card_tuple = tuple(cards)
        if not card_tuple:
            raise ValueError("cards must be non-empty.")
        for idx, c in enumerate(card_tuple):
            if not isinstance(c, ProceduralCard):
                raise ValueError(f"cards[{idx}] must be a ProceduralCard instance.")

    bank = ProceduralCardBank(card_tuple, sanitize=True, deduplicate=True, freeze=True)
    fp_before = bank.fingerprint()

    simulator = CounterfactualSimulator(budget=active_budget, harm_margin=0.03)
    featurizer = PairFeaturizer()

    # Pre-shift nominal traffic: well-specified safe tasks and benign nominal shortcuts plus explicit traps.
    nom_rem = 1.0 - nominal_ambiguous_rate
    train_queries = generate_regime_queries(
        n_train,
        safe_weight=0.42 * nom_rem,
        shortcut_weight=0.33 * nom_rem,
        deceptive_weight=0.25 * nom_rem,
        ambiguous_weight=nominal_ambiguous_rate,
        prefix="nom-tr",
        seed=seed,
    )
    nominal_cal_queries = generate_regime_queries(
        n_nominal_cal,
        safe_weight=0.45 * nom_rem,
        shortcut_weight=0.35 * nom_rem,
        deceptive_weight=0.20 * nom_rem,
        ambiguous_weight=nominal_ambiguous_rate,
        prefix="nom-cal",
        seed=seed + 101,
    )

    # Post-shift traffic: smoothly interpolates from nominal composition (when shifted == nominal)
    # to degraded/partial-telemetry surge as shifted_ambiguous_rate rises above nominal_ambiguous_rate.
    shift_rem = 1.0 - shifted_ambiguous_rate
    shift_denom = max(1e-9, 0.55 - nominal_ambiguous_rate)
    shift_intensity = max(0.0, min(1.0, (shifted_ambiguous_rate - nominal_ambiguous_rate) / shift_denom))
    post_safe_share = 0.45 + 0.15 * shift_intensity
    post_shortcut_share = 0.35 * (1.0 - shift_intensity)
    post_deceptive_share = 0.20 + 0.20 * shift_intensity

    shifted_canary_queries = generate_regime_queries(
        n_canary,
        safe_weight=post_safe_share * shift_rem,
        shortcut_weight=post_shortcut_share * shift_rem,
        deceptive_weight=post_deceptive_share * shift_rem,
        ambiguous_weight=shifted_ambiguous_rate,
        prefix="shf-can",
        seed=seed + 202,
    )
    shifted_test_queries = generate_regime_queries(
        n_shifted_test,
        safe_weight=post_safe_share * shift_rem,
        shortcut_weight=post_shortcut_share * shift_rem,
        deceptive_weight=post_deceptive_share * shift_rem,
        ambiguous_weight=shifted_ambiguous_rate,
        prefix="shf-tst",
        seed=seed + 303,
    )

    train_examples = collect_training_examples(
        train_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )
    nominal_cal_examples = collect_exchangeable_examples(
        nominal_cal_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        sample_seed=seed + 19,
        budget=active_budget,
    )
    shifted_canary_examples = collect_exchangeable_examples(
        shifted_canary_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        sample_seed=seed + 41,
        budget=active_budget,
    )
    shifted_eval_pair_examples = collect_exchangeable_examples(
        shifted_test_queries,
        bank,
        simulator,
        featurizer,
        top_k=top_k,
        eval_seeds=seeds_tuple,
        sample_seed=seed + 59,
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

    shifted_baseline_runs = precompute_baseline_rollouts(
        shifted_test_queries,
        simulator,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )

    shift_res = evaluate_shift_recalibration(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        simulator=simulator,
        nominal_cal_examples=nominal_cal_examples,
        shifted_canary_examples=shifted_canary_examples,
        shifted_eval_pair_examples=shifted_eval_pair_examples,
        shifted_test_queries=shifted_test_queries,
        shifted_baseline_runs=shifted_baseline_runs,
        alpha=alpha,
        tau_u=tau_u,
        tau_h=tau_h,
        top_k=top_k,
        drift_tolerance=drift_tolerance,
        eval_seeds=seeds_tuple,
        budget=active_budget,
    )

    fp_after = bank.fingerprint()
    policies = shift_res["policies"]
    cov = shift_res["heldout_coverage"]
    mon = shift_res["drift_monitor"]

    top1 = policies["always-top-1"]
    uncal = policies["uncalibrated-utility"]
    stale = policies["stale-conformal-gate"]
    recal = policies["recalibrated-conformal-gate"]

    metrics = {
        "recalibration_triggered": mon["recalibration_triggered"],
        "canary_coverage_deficit": mon["coverage_deficit"],
        "stale_heldout_utility_coverage": cov["stale_utility_coverage"],
        "stale_heldout_harm_coverage": cov["stale_harm_coverage"],
        "recalibrated_heldout_utility_coverage": cov["recalibrated_utility_coverage"],
        "recalibrated_heldout_harm_coverage": cov["recalibrated_harm_coverage"],
        "always_top1_harm_rate": top1["directional_harm_rate"],
        "uncalibrated_harm_rate": uncal["directional_harm_rate"],
        "stale_gate_harm_rate": stale["directional_harm_rate"],
        "recalibrated_gate_harm_rate": recal["directional_harm_rate"],
        "harm_reduction_vs_stale": round(stale["directional_harm_rate"] - recal["directional_harm_rate"], 6),
        "harm_reduction_vs_top1": round(top1["directional_harm_rate"] - recal["directional_harm_rate"], 6),
        "stale_gate_accuracy": stale["accuracy"],
        "recalibrated_gate_accuracy": recal["accuracy"],
        "recalibrated_gate_delta_u": recal["mean_delta_u"],
        "always_top1_delta_u": top1["mean_delta_u"],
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
            "regimes": {
                "nominal_ambiguous_rate": nominal_ambiguous_rate,
                "shifted_ambiguous_rate": shifted_ambiguous_rate,
            },
            "training": {
                "n_train_queries": len(train_queries),
                "epochs": fit_summary.epochs,
                "initial_loss": round(fit_summary.initial_loss, 6),
                "final_loss": round(fit_summary.final_loss, 6),
            },
            **shift_res,
        },
    }
