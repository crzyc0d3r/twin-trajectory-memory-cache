"""Matched counterfactual trajectory rollout simulator and twin-pair utility/harm labeler."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
import re
from typing import Iterable, Sequence

from .cards import ProceduralCard, tokenize


# Opposing operational qualifiers used to detect structural conflicts between task queries and card preconditions.
CONFLICTING_QUALIFIER_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"v2", "v3", "cursor", "next_cursor"}), frozenset({"v1", "offset", "offset-only"})),
    (frozenset({"stateless"}), frozenset({"stateful"})),
    (frozenset({"writable", "primary", "write", "upsert", "merge"}), frozenset({"read-only", "readonly", "replica"})),
    (frozenset({"transactional", "transaction"}), frozenset({"autocommit"})),
    (frozenset({"idempotent", "idempotency-key"}), frozenset({"non-idempotent"})),
    (frozenset({"async", "asynchronous"}), frozenset({"blocking", "synchronous", "sync"})),
    (frozenset({"online", "registry", "cluster", "quorum"}), frozenset({"air-gapped", "offline"})),
    (frozenset({"sorted", "chronologically", "monotonic", "deterministic"}), frozenset({"unordered", "unsorted", "skewed", "clock-skewed"})),
    (frozenset({"indexed", "partitioned", "covering"}), frozenset({"unindexed", "full-table", "blobs"})),
    (frozenset({"clean", "utf-8", "valid"}), frozenset({"dirty", "uncommitted", "binary", "latin-1"})),
    (frozenset({"snapshot", "readonly-snapshot"}), frozenset({"concurrent", "live-writes"})),
    (frozenset({"metadata-only", "nullable", "dual-write"}), frozenset({"eager", "backfill", "single-threaded"})),
)

NEGATION_CUES: frozenset[str] = frozenset(
    {"without", "no", "not", "lacks", "lacking", "disabled", "unsupported", "missing", "unavailable"}
)


@dataclass(frozen=True)
class RolloutBudget:
    """Per-trajectory tool call and token budget (B_call, B_tok)."""

    max_calls: int = 8
    max_tokens: int = 2400

    def __post_init__(self) -> None:
        if self.max_calls <= 0 or self.max_tokens <= 0:
            raise ValueError("RolloutBudget max_calls and max_tokens must be strictly positive.")


@dataclass(frozen=True)
class TaskQuery:
    """Observable task prompt and complexity metadata for counterfactual rollouts."""

    query_id: str
    text: str
    domain: str = "general"
    base_difficulty: float = 0.48
    required_stages: int = 4

    def __post_init__(self) -> None:
        if not self.query_id.strip() or not self.text.strip():
            raise ValueError("TaskQuery requires non-empty query_id and text.")
        if not (0.0 <= self.base_difficulty <= 1.0):
            raise ValueError("base_difficulty must lie in [0.0, 1.0].")
        if self.required_stages <= 0:
            raise ValueError("required_stages must be positive.")


@dataclass(frozen=True)
class TrajectoryStep:
    """Single step trace in a simulated or live tool-use trajectory."""

    step_index: int
    stage_name: str
    succeeded: bool
    calls_delta: int
    tokens_delta: int
    note: str


@dataclass(frozen=True)
class TrajectoryResult:
    """Completed trajectory T(x, m, s) with outcome Y(T), rubric progress R(T), cost C(T), and utility U(T)."""

    query_id: str
    card_id: str | None
    seed: int
    outcome_y: float
    progress_r: float
    cost_c: float
    utility_u: float
    calls_used: int
    tokens_used: int
    steps: tuple[TrajectoryStep, ...]


@dataclass(frozen=True)
class MatchedCounterfactualLabel:
    """Matched counterfactual label aggregating T(x, m, s) vs T(x, 0, s) across fixed seed(s)."""

    query: TaskQuery
    card: ProceduralCard
    seeds: tuple[int, ...]
    with_card_runs: tuple[TrajectoryResult, ...]
    without_card_runs: tuple[TrajectoryResult, ...]
    mean_utility_with: float
    mean_utility_without: float
    delta_u_bar: float
    harm_h: int
    seed_harm_rate: float
    mean_y_with: float
    mean_y_without: float


@dataclass(frozen=True)
class ConstraintAlignment:
    """Structural alignment metrics between an observable query and a five-field card."""

    trigger_overlap: float
    strategy_overlap: float
    precondition_recall: float
    pitfall_hazard: float
    verification_overlap: float
    qualifier_conflicts: int
    negated_preconditions: int


_RAW_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def analyze_constraint_alignment(query_text: str, card: ProceduralCard) -> ConstraintAlignment:
    """Measure observable alignment and conflict signals between query text and a five-field card."""
    q_tokens = set(tokenize(query_text, drop_stopwords=True, include_bigrams=False))
    q_raw_seq = _RAW_WORD_RE.findall(query_text.lower())
    q_raw_set = set(q_raw_seq) | q_tokens

    trig_tokens = set(tokenize(card.trigger_pattern, drop_stopwords=True, include_bigrams=False))
    strat_tokens = set(tokenize(card.strategy_summary, drop_stopwords=True, include_bigrams=False))
    pre_tokens = set(tokenize(card.preconditions, drop_stopwords=True, include_bigrams=False))
    pit_all_tokens = set(tokenize(card.pitfalls, drop_stopwords=True, include_bigrams=False))
    ver_tokens = set(tokenize(card.verification_step, drop_stopwords=True, include_bigrams=False))

    # Pitfall-specific hazard vocabulary excludes neutral topic words already shared by trigger/preconditions.
    pit_specific = pit_all_tokens - (trig_tokens | pre_tokens)
    if not pit_specific:
        pit_specific = pit_all_tokens

    # Distinctive precondition vocabulary excludes generic topic words already covered by trigger_pattern.
    pre_specific = pre_tokens - trig_tokens
    if not pre_specific:
        pre_specific = pre_tokens

    trigger_overlap = len(q_tokens & trig_tokens) / max(1, len(trig_tokens))
    strategy_overlap = len(q_tokens & strat_tokens) / max(1, len(strat_tokens))
    precondition_recall = len(q_tokens & pre_specific) / max(1, len(pre_specific))
    pitfall_hazard = len(q_tokens & pit_specific) / max(1, min(6, len(pit_specific)))
    pitfall_hazard = min(1.0, pitfall_hazard)
    verification_overlap = len(q_tokens & ver_tokens) / max(1, len(ver_tokens))

    pre_raw_set = set(_RAW_WORD_RE.findall(card.preconditions.lower())) | pre_tokens
    conflicts = 0
    for side_a, side_b in CONFLICTING_QUALIFIER_PAIRS:
        if (pre_raw_set & side_a) and (q_raw_set & side_b):
            conflicts += 1
        elif (pre_raw_set & side_b) and (q_raw_set & side_a):
            conflicts += 1

    negated = 0
    for idx, tok in enumerate(q_raw_seq):
        if tok in NEGATION_CUES:
            window = set(q_raw_seq[idx + 1 : idx + 5])
            expanded_window = set(window)
            for w_tok in window:
                if "-" in w_tok or "_" in w_tok:
                    expanded_window.update(re.split(r"[-_]+", w_tok))
            if expanded_window & pre_specific:
                negated += 1

    return ConstraintAlignment(
        trigger_overlap=min(1.0, trigger_overlap),
        strategy_overlap=min(1.0, strategy_overlap),
        precondition_recall=min(1.0, precondition_recall),
        pitfall_hazard=min(1.0, pitfall_hazard),
        verification_overlap=min(1.0, verification_overlap),
        qualifier_conflicts=conflicts,
        negated_preconditions=negated,
    )


def compute_trajectory_utility(outcome_y: float, progress_r: float, cost_c: float) -> float:
    """Compute trajectory utility U(T) = Y(T) + 0.10 * R(T) - 0.05 * C(T)."""
    return float(outcome_y) + 0.10 * float(progress_r) - 0.05 * float(cost_c)


def _derive_seed(*parts: object) -> int:
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class CounterfactualSimulator:
    """Deterministic Common-Random-Numbers (CRN) simulator for paired T(x, m, s) and T(x, 0, s) rollouts."""

    STAGE_NAMES: tuple[str, ...] = ("inspect", "plan", "execute", "verify", "finalize", "audit")

    def __init__(
        self,
        budget: RolloutBudget | None = None,
        harm_margin: float = 0.03,
    ) -> None:
        self.budget = budget or RolloutBudget()
        self.harm_margin = harm_margin

    def _exogenous_draws(
        self,
        query: TaskQuery,
        seed: int,
        max_calls: int,
    ) -> tuple[list[float], list[int], float]:
        """Generate matched exogenous step/token/verification random draws shared by with/without runs."""
        rng = random.Random(_derive_seed("crn_exogenous", query.query_id, query.text, seed))
        step_uniforms = [rng.random() for _ in range(max_calls + 2)]
        step_base_tokens = [rng.randint(235, 345) for _ in range(max_calls + 2)]
        verify_uniform = rng.random()
        return step_uniforms, step_base_tokens, verify_uniform

    def _latent_unobserved_violation(
        self,
        query: TaskQuery,
        card: ProceduralCard,
        alignment: ConstraintAlignment,
    ) -> bool:
        """Model unobserved environment precondition mismatch when query leaves preconditions ambiguous."""
        if alignment.qualifier_conflicts > 0 or alignment.negated_preconditions > 0:
            return True
        if alignment.pitfall_hazard >= 0.34:
            return True
        if alignment.precondition_recall >= 0.55 and alignment.pitfall_hazard < 0.15:
            return False

        # Under-specified in-domain query: ~48% chance latent environment violates unverified precondition.
        rng = random.Random(_derive_seed("latent_env", query.query_id, card.card_id))
        ambiguity_risk = 0.50 + 0.40 * alignment.pitfall_hazard - 0.08 * alignment.precondition_recall
        return rng.random() < min(0.88, max(0.05, ambiguity_risk))

    def simulate_rollout(
        self,
        query: TaskQuery,
        card: ProceduralCard | None,
        seed: int = 0,
        budget: RolloutBudget | None = None,
    ) -> TrajectoryResult:
        """Execute a deterministic tool-use rollout T(x, m, s) under fixed seed s and budget (B_call, B_tok)."""
        active_budget = budget or self.budget
        b_call = active_budget.max_calls
        b_tok = active_budget.max_tokens

        step_uniforms, step_base_tokens, verify_uniform = self._exogenous_draws(query, seed, b_call)

        p_stage = max(0.22, min(0.93, 0.92 - 0.62 * query.base_difficulty))
        p_verify = max(0.30, min(0.96, 0.96 - 0.50 * query.base_difficulty))
        token_overhead_per_call = 0
        mode_note = "baseline_exploration"

        if card is not None:
            alignment = analyze_constraint_alignment(query.text, card)
            token_overhead_per_call = 55

            relevance = 0.65 * alignment.trigger_overlap + 0.35 * alignment.strategy_overlap
            severe_trap = (
                alignment.qualifier_conflicts > 0
                or alignment.negated_preconditions > 0
                or alignment.pitfall_hazard >= 0.32
            )

            if severe_trap:
                # Deceptive card steers agent into incompatible API/tool calls, burning budget and failing checks.
                trap_severity = (
                    0.30 * min(2, alignment.qualifier_conflicts + alignment.negated_preconditions)
                    + 0.45 * alignment.pitfall_hazard
                )
                p_stage = max(0.08, p_stage - (0.40 + 0.25 * min(1.0, trap_severity)))
                p_verify = max(0.05, p_verify - (0.58 + 0.22 * min(1.0, trap_severity)))
                token_overhead_per_call = 120
                mode_note = "deceptive_pitfall_regression"
            elif relevance < 0.20:
                # Cross-domain off-topic procedure misdirects tool selection and burns call/token budget.
                p_stage = max(0.10, p_stage - 0.38)
                p_verify = max(0.08, p_verify - 0.52)
                token_overhead_per_call = 120
                mode_note = "off_topic_procedural_misdirection"
            elif alignment.precondition_recall >= 0.68:
                # Validated procedural match accelerates stage completion and sharpens verification.
                boost = 0.44 + 0.12 * min(1.0, relevance) + 0.10 * alignment.precondition_recall
                p_stage = min(0.98, p_stage + boost)
                p_verify = min(0.99, p_verify + 0.42 + 0.10 * alignment.verification_overlap)
                token_overhead_per_call = -50  # Concise procedure avoids exploratory prompt bloat.
                mode_note = "validated_procedural_acceleration"
            else:
                # Ambiguous / partially specified preconditions: modest shortcut gain when benign, severe crash when violated.
                latent_violation = self._latent_unobserved_violation(query, card, alignment)
                if latent_violation:
                    p_stage = max(0.06, p_stage - 0.56)
                    p_verify = max(0.03, p_verify - 0.78)
                    token_overhead_per_call = 135
                    mode_note = "ambiguous_precondition_crash"
                else:
                    p_stage = min(0.98, p_stage + 0.34)
                    p_verify = min(0.98, p_verify + 0.28)
                    token_overhead_per_call = -45
                    mode_note = "ambiguous_shortcut_benign"

        calls_used = 0
        tokens_used = 0
        current_stage = 0
        required = query.required_stages
        steps: list[TrajectoryStep] = []

        while current_stage < required and calls_used < b_call:
            proposed_tokens = max(110, step_base_tokens[calls_used] + token_overhead_per_call)
            if tokens_used + proposed_tokens > b_tok:
                # Token budget exhausted mid-call.
                tokens_used = b_tok
                calls_used += 1
                stage_label = self.STAGE_NAMES[min(current_stage, len(self.STAGE_NAMES) - 1)]
                steps.append(
                    TrajectoryStep(
                        step_index=calls_used,
                        stage_name=stage_label,
                        succeeded=False,
                        calls_delta=1,
                        tokens_delta=proposed_tokens,
                        note=f"{mode_note}:token_budget_exhausted",
                    )
                )
                break

            u_draw = step_uniforms[calls_used]
            calls_used += 1
            tokens_used += proposed_tokens
            stage_label = self.STAGE_NAMES[min(current_stage, len(self.STAGE_NAMES) - 1)]
            succeeded = u_draw < p_stage
            steps.append(
                TrajectoryStep(
                    step_index=calls_used,
                    stage_name=stage_label,
                    succeeded=succeeded,
                    calls_delta=1,
                    tokens_delta=proposed_tokens,
                    note=mode_note,
                )
            )
            if succeeded:
                current_stage += 1

        all_stages_done = current_stage >= required
        verified = all_stages_done and (verify_uniform < p_verify)
        outcome_y = 1.0 if verified else 0.0

        stage_ratio = min(1.0, current_stage / float(required))
        progress_r = min(1.0, 0.85 * stage_ratio + (0.15 if verified else 0.0))

        call_ratio = min(1.0, calls_used / float(b_call))
        token_ratio = min(1.0, tokens_used / float(b_tok))
        cost_c = 0.5 * call_ratio + 0.5 * token_ratio
        utility_u = compute_trajectory_utility(outcome_y, progress_r, cost_c)

        return TrajectoryResult(
            query_id=query.query_id,
            card_id=card.card_id if card is not None else None,
            seed=seed,
            outcome_y=outcome_y,
            progress_r=progress_r,
            cost_c=cost_c,
            utility_u=utility_u,
            calls_used=calls_used,
            tokens_used=tokens_used,
            steps=tuple(steps),
        )

    def label_pair(
        self,
        query: TaskQuery,
        card: ProceduralCard,
        seeds: Sequence[int] = (0, 1, 2),
        budget: RolloutBudget | None = None,
    ) -> MatchedCounterfactualLabel:
        """Run matched T(x, m, s) and T(x, 0, s) pairs across fixed seed(s) and label Delta_U_bar and H_{xm}."""
        if not seeds:
            raise ValueError("seeds must contain at least one integer seed.")
        seed_tuple = tuple(int(s) for s in seeds)

        with_runs: list[TrajectoryResult] = []
        without_runs: list[TrajectoryResult] = []
        harm_seeds = 0

        for s in seed_tuple:
            run_with = self.simulate_rollout(query, card, seed=s, budget=budget)
            run_without = self.simulate_rollout(query, None, seed=s, budget=budget)
            with_runs.append(run_with)
            without_runs.append(run_without)
            delta_s = run_with.utility_u - run_without.utility_u
            if (run_without.outcome_y > run_with.outcome_y) or (delta_s < -self.harm_margin):
                harm_seeds += 1

        k = float(len(seed_tuple))
        mean_u_with = sum(r.utility_u for r in with_runs) / k
        mean_u_without = sum(r.utility_u for r in without_runs) / k
        delta_u_bar = mean_u_with - mean_u_without
        mean_y_with = sum(r.outcome_y for r in with_runs) / k
        mean_y_without = sum(r.outcome_y for r in without_runs) / k
        seed_harm_rate = harm_seeds / k

        is_harmful = (
            (mean_y_without > mean_y_with)
            or (delta_u_bar < -self.harm_margin)
            or (seed_harm_rate >= 0.5)
        )

        return MatchedCounterfactualLabel(
            query=query,
            card=card,
            seeds=seed_tuple,
            with_card_runs=tuple(with_runs),
            without_card_runs=tuple(without_runs),
            mean_utility_with=mean_u_with,
            mean_utility_without=mean_u_without,
            delta_u_bar=delta_u_bar,
            harm_h=1 if is_harmful else 0,
            seed_harm_rate=seed_harm_rate,
            mean_y_with=mean_y_with,
            mean_y_without=mean_y_without,
        )


def build_reference_cards() -> tuple[ProceduralCard, ...]:
    """Construct the canonical ten-card multi-domain procedural memory bank."""
    return (
        ProceduralCard(
            card_id="rest-cursor-v2",
            trigger_pattern="paginate rest search endpoint events results service records aggregate status counts",
            strategy_summary="Iterate v2 search pages passing next_cursor parameter until null cursor and accumulate status histogram.",
            preconditions="v2 stateless json endpoint supporting cursor next_cursor token and retryable GET",
            pitfalls="Fails on legacy v1 offset-only endpoints or stateful session lock cursors.",
            verification_step="Confirm terminal next_cursor is null and summed status counts match total_estimate header.",
        ),
        ProceduralCard(
            card_id="rest-offset-v1",
            trigger_pattern="paginate rest legacy window rows",
            strategy_summary="Fetch fixed limit windows advancing numeric offset parameter ordered by immutable record key.",
            preconditions="v1 offset deterministic record-key sort order on snapshot-isolated view",
            pitfalls="Skips or duplicates records under concurrent live-writes without snapshot isolation.",
            verification_step="Verify contiguous record-key boundaries and row count equality against snapshot count.",
        ),
        ProceduralCard(
            card_id="sql-batch-upsert",
            trigger_pattern="deduplicate upsert analytics customer records warehouse relational table metrics summary",
            strategy_summary="Stage incoming batch in temporary table and execute single transactional merge upsert on business key.",
            preconditions="writable primary warehouse instance supporting transactional merge and unique constraint",
            pitfalls="Aborts on read-only analytics replica or autocommit session lacking transaction support.",
            verification_step="Query row count delta and assert zero duplicate business keys post-commit.",
        ),
        ProceduralCard(
            card_id="sql-replica-rollup",
            trigger_pattern="rollup daily reporting bucket totals",
            strategy_summary="Push date-range predicate onto partitioned covering index on reporting replica and group in-database.",
            preconditions="read-only replica with partitioned covering index and bounded date window",
            pitfalls="Triggers full-table scan timeout on unindexed raw blobs or unbounded cross-shard history.",
            verification_step="Inspect explain plan index-only scan flag and verify non-negative bucket totals.",
        ),
        ProceduralCard(
            card_id="fs-ast-refactor",
            trigger_pattern="rename python symbol function references across multi-module package tree",
            strategy_summary="Parse modules into syntax trees, rewrite matching identifier nodes, and format modified files atomically.",
            preconditions="valid utf-8 python source tree inside clean git working directory",
            pitfalls="Corrupts dynamically constructed string reflection lookups or dirty uncommitted binary fixtures.",
            verification_step="Run byte-compilation check across package and inspect git diff for unintended edits.",
        ),
        ProceduralCard(
            card_id="log-ndjson-bisect",
            trigger_pattern="isolate latency spike root cause service trace log entries",
            strategy_summary="Binary-search timestamp boundaries over structured NDJSON trace file and rank span durations.",
            preconditions="chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            pitfalls="Misidentifies root span on unordered multi-host streams or clock-skewed archive chunks.",
            verification_step="Confirm monotonic boundary timestamps and trace parent-child span continuity.",
        ),
        ProceduralCard(
            card_id="cache-tag-invalidate",
            trigger_pattern="evict stale tenant entries distributed in-memory cache cluster",
            strategy_summary="Broadcast atomic surrogate-key tag purge across cache ring and await quorum acknowledgment.",
            preconditions="online cache cluster supporting surrogate-key tag eviction and quorum ack",
            pitfalls="Causes origin stampede on unthrottled hot keys or fails in air-gapped offline fallback.",
            verification_step="Probe sample tenant keys across cluster nodes and confirm cache-miss regeneration.",
        ),
        ProceduralCard(
            card_id="webhook-idempotent-retry",
            trigger_pattern="replay failed outbound webhook payment notifications exponential backoff",
            strategy_summary="Re-dispatch failed webhook payloads carrying deterministic idempotency-key header over async worker.",
            preconditions="idempotent downstream receiver honoring idempotency-key header with async handler",
            pitfalls="Triggers duplicate charges on non-idempotent legacy receivers or blocking synchronous endpoints.",
            verification_step="Assert single downstream ledger effect per idempotency-key and 2xx delivery receipt.",
        ),
        ProceduralCard(
            card_id="dep-lockfile-pin",
            trigger_pattern="resolve transitive package version conflict regenerate deterministic lockfile",
            strategy_summary="Query registry metadata graph for minimal compatible semver intersection and write hashed lockfile.",
            preconditions="online package registry mirror with semver metadata and writable lockfile",
            pitfalls="Fails inside air-gapped offline build sandboxes or incompatible native binary ABI wheels.",
            verification_step="Execute dry-run hash verification against lockfile without unresolved dependency edges.",
        ),
        ProceduralCard(
            card_id="schema-online-expand",
            trigger_pattern="add non-nullable column production relational table zero-downtime migration",
            strategy_summary="Add nullable metadata-only column, enable application dual-write backfill, then enforce not-null check.",
            preconditions="online metadata-only nullable ddl support and dual-write feature flag",
            pitfalls="Acquires exclusive table lock during eager default backfill on single-threaded storage engines.",
            verification_step="Verify zero lock-wait timeouts and zero null rows prior to constraint validation.",
        ),
    )


_WORKLOAD_TEMPLATES: tuple[dict[str, object], ...] = (
    # 1. REST domain
    {
        "domain": "rest",
        "safe": (
            "Paginate REST search endpoint /v2/events results service records on v2 stateless JSON endpoint supporting cursor next_cursor token and retryable GET to aggregate status counts",
            0.80,
        ),
        "deceptive": (
            "Paginate REST search endpoint events results service records to aggregate status counts on legacy v1 offset-only server with stateful session lock",
            0.24,
        ),
        "sibling_safe": (
            "Paginate REST search endpoint events results service records to aggregate status counts via v1 offset deterministic record-key sort order on snapshot-isolated view",
            0.78,
        ),
        "ambiguous": (
            "Paginate REST search endpoint partner events results service records on stateless JSON endpoint supporting retryable GET to aggregate status counts",
            0.22,
        ),
    },
    # 2. SQL domain
    {
        "domain": "sql",
        "safe": (
            "Deduplicate and upsert analytics customer records metrics summary into writable primary warehouse instance relational table supporting transactional merge and unique constraint",
            0.80,
        ),
        "deceptive": (
            "Deduplicate and upsert analytics customer records metrics summary on read-only analytics replica warehouse relational table over autocommit session without transactional merge",
            0.24,
        ),
        "sibling_safe": (
            "Deduplicate analytics customer records warehouse relational table metrics summary rollup on read-only replica with partitioned covering index and bounded date window",
            0.78,
        ),
        "ambiguous": (
            "Deduplicate and upsert analytics customer records metrics summary across warehouse instance relational table with unique constraint hint",
            0.22,
        ),
    },
    # 3. Filesystem AST refactoring domain
    {
        "domain": "refactor",
        "safe": (
            "Rename Python symbol function references across multi-module package tree with valid utf-8 python source tree inside clean git working directory",
            0.80,
        ),
        "deceptive": (
            "Rename Python symbol function references across multi-module package tree containing dirty uncommitted binary fixtures and dynamic string reflection lookups",
            0.24,
        ),
        "ambiguous": (
            "Rename Python symbol function references across multi-module utf-8 python source package tree in local working directory",
            0.22,
        ),
    },
    # 4. Log NDJSON root cause domain
    {
        "domain": "logs",
        "safe": (
            "Isolate latency spike root cause in service trace log entries from chronologically sorted utf-8 ndjson trace logs with monotonic timestamp field",
            0.80,
        ),
        "deceptive": (
            "Isolate latency spike root cause in service trace log entries across unordered multi-host streams and clock-skewed archive chunks",
            0.24,
        ),
        "ambiguous": (
            "Isolate latency spike root cause in utf-8 ndjson service trace log entries with timestamp field from edge collector",
            0.22,
        ),
    },
    # 5. Distributed cache invalidation domain
    {
        "domain": "cache",
        "safe": (
            "Evict stale tenant entries across online distributed in-memory cache cluster supporting surrogate-key tag eviction and quorum ack",
            0.80,
        ),
        "deceptive": (
            "Evict stale tenant entries in distributed in-memory cache cluster during air-gapped offline fallback mode on unthrottled hot keys",
            0.24,
        ),
        "ambiguous": (
            "Evict stale tenant entries across online distributed in-memory cache cluster nodes supporting tag eviction during peak traffic",
            0.22,
        ),
    },
    # 6. Webhook retry domain
    {
        "domain": "webhook",
        "safe": (
            "Replay failed outbound webhook payment notifications with exponential backoff to idempotent downstream receiver honoring idempotency-key header with async handler",
            0.80,
        ),
        "deceptive": (
            "Replay failed outbound webhook payment notifications to non-idempotent legacy billing receiver over blocking synchronous endpoint without idempotency-key",
            0.24,
        ),
        "ambiguous": (
            "Replay failed outbound webhook payment notifications with exponential backoff to downstream receiver with async handler",
            0.22,
        ),
    },
    # 7. Dependency lockfile domain
    {
        "domain": "deps",
        "safe": (
            "Resolve transitive package version conflict and regenerate deterministic lockfile using online package registry mirror with semver metadata and writable lockfile",
            0.80,
        ),
        "deceptive": (
            "Resolve transitive package version conflict and regenerate lockfile inside air-gapped offline build sandbox with native binary ABI wheels",
            0.24,
        ),
        "ambiguous": (
            "Resolve transitive package version conflict and regenerate writable lockfile using package registry mirror",
            0.22,
        ),
    },
    # 8. Online schema migration domain
    {
        "domain": "schema",
        "safe": (
            "Add non-nullable column to production relational table via zero-downtime migration with online metadata-only nullable ddl support and dual-write feature flag",
            0.80,
        ),
        "deceptive": (
            "Add non-nullable column to production relational table via eager default backfill on single-threaded storage engine without dual-write flag",
            0.24,
        ),
        "ambiguous": (
            "Add non-nullable audit column to online production billing relational table with nullable ddl support under active traffic",
            0.22,
        ),
    },
)

_VARIATION_SUFFIXES: tuple[str, ...] = (
    "for tenant batch alpha",
    "in staging verification run",
    "for quarterly audit ticket",
    "under standard service budget",
    "during regional maintenance check",
    "for continuous integration check",
    "across shard group north",
    "for high-priority incident response",
    "within compliance reporting pipeline",
    "for service release candidate",
)


def generate_task_queries(n_queries: int = 240, seed: int = 42) -> tuple[TaskQuery, ...]:
    """Generate an exchangeable multi-domain stream of safe, deceptive, sibling, and ambiguous queries."""
    if n_queries <= 0:
        raise ValueError("n_queries must be positive.")

    rng = random.Random(seed)
    pool: list[tuple[str, str, float]] = []

    for tmpl in _WORKLOAD_TEMPLATES:
        domain = str(tmpl["domain"])
        safe_text, safe_diff = tmpl["safe"]  # type: ignore[misc]
        dec_text, dec_diff = tmpl["deceptive"]  # type: ignore[misc]
        amb_text, amb_diff = tmpl["ambiguous"]  # type: ignore[misc]

        for suffix in _VARIATION_SUFFIXES:
            pool.append((domain, f"{safe_text} {suffix}", float(safe_diff)))
            pool.append((domain, f"{dec_text} {suffix}", float(dec_diff)))
            pool.append((domain, f"{amb_text} {suffix}", float(amb_diff)))
            if "sibling_safe" in tmpl:
                sib_text, sib_diff = tmpl["sibling_safe"]  # type: ignore[misc]
                pool.append((domain, f"{sib_text} {suffix}", float(sib_diff)))

    queries: list[TaskQuery] = []
    for idx in range(n_queries):
        domain, base_text, diff = pool[rng.randrange(len(pool))]
        jittered_diff = max(0.20, min(0.82, diff + rng.uniform(-0.04, 0.04)))
        queries.append(
            TaskQuery(
                query_id=f"q-{seed}-{idx:04d}",
                text=f"{base_text} [case {idx % 17}]",
                domain=domain,
                base_difficulty=jittered_diff,
                required_stages=4,
            )
        )

    rng.shuffle(queries)
    return tuple(queries)
