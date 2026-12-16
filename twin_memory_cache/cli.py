"""Command-line benchmark comparing risk-gated selective procedural memory against baselines."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import sys
from typing import Sequence

from .calibration import (
    ConformalMargins,
    CoverageReport,
    RiskGatedMemoryGate,
    SplitConformalCalibrator,
)
from .cards import ProceduralCardBank
from .counterfactual import (
    CounterfactualSimulator,
    RolloutBudget,
    TaskQuery,
    build_reference_cards,
    generate_task_queries,
)
from .llm_adapter import TrajectoryLLMAdapter
from .selector import FitSummary, PairFeaturizer, TrainingExample, TwoHeadSelector


POLICIES: tuple[str, ...] = (
    "no-memory",
    "always-top-1",
    "uncalibrated-utility",
    "conformal-risk-gated",
)


@dataclass(frozen=True)
class PolicyMetrics:
    """Aggregated evaluation metrics for a memory admission policy across held-out test queries."""

    policy: str
    n_queries: int
    admission_rate: float
    reranked_rate: float
    accuracy: float
    mean_utility: float
    mean_delta_utility: float
    directional_harm_rate: float
    mean_cost: float


@dataclass(frozen=True)
class SpotlightCase:
    """Illustrative deceptive test query contrasting always-top-1 against conformal-risk-gated."""

    query_id: str
    query_excerpt: str
    top1_card_id: str
    top1_lexical_score: float
    top1_mu_hat: float
    top1_p_hat: float
    top1_ucb_harm: float
    top1_delta_u: float
    gated_admitted_card_id: str | None
    gated_delta_u: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete benchmark output covering training, conformal calibration, and policy comparison."""

    bank_size: int
    bank_fingerprint_before: str
    bank_fingerprint_after: str
    fingerprint_invariant_holds: bool
    active_adapter_provider: str
    fit_summary: FitSummary
    margins: ConformalMargins
    test_coverage: CoverageReport
    policy_metrics: tuple[PolicyMetrics, ...]
    spotlights: tuple[SpotlightCase, ...]


def _collect_labeled_examples(
    queries: Sequence[TaskQuery],
    bank: ProceduralCardBank,
    simulator: CounterfactualSimulator,
    featurizer: PairFeaturizer,
    top_k: int,
    seeds: Sequence[int],
) -> list[TrainingExample]:
    labels = []
    for q in queries:
        retrieved = bank.retrieve(q.text, top_k=top_k)
        for rc in retrieved:
            lbl = simulator.label_pair(q, rc.card, seeds=seeds)
            labels.append((q, rc, lbl))

    examples: list[TrainingExample] = []
    for q, rc, lbl in labels:
        feats = featurizer.featurize(q.text, rc, bank=bank)
        examples.append(
            TrainingExample(
                features=feats,
                delta_u_bar=lbl.delta_u_bar,
                harm_h=lbl.harm_h,
                query_id=q.query_id,
                card_id=rc.card.card_id,
            )
        )
    return examples


def _collect_exchangeable_query_pairs(
    queries: Sequence[TaskQuery],
    bank: ProceduralCardBank,
    simulator: CounterfactualSimulator,
    featurizer: PairFeaturizer,
    top_k: int,
    seeds: Sequence[int],
    sample_seed: int,
) -> list[TrainingExample]:
    """Sample one i.i.d. retrieved candidate per independent query to preserve strict exchangeability."""
    rng = random.Random(sample_seed)
    examples: list[TrainingExample] = []
    for q in queries:
        retrieved = bank.retrieve(q.text, top_k=top_k)
        if not retrieved:
            continue
        rc = retrieved[rng.randrange(len(retrieved))]
        lbl = simulator.label_pair(q, rc.card, seeds=seeds)
        feats = featurizer.featurize(q.text, rc, bank=bank)
        examples.append(
            TrainingExample(
                features=feats,
                delta_u_bar=lbl.delta_u_bar,
                harm_h=lbl.harm_h,
                query_id=q.query_id,
                card_id=rc.card.card_id,
            )
        )
    return examples


def run_benchmark(
    *,
    n_train: int = 120,
    n_cal: int = 180,
    n_test: int = 180,
    top_k: int = 5,
    alpha: float = 0.10,
    tau_u: float = 0.02,
    tau_h: float = 0.35,
    epochs: int = 240,
    seed: int = 42,
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> BenchmarkReport:
    """Train, calibrate, and benchmark all four procedural memory admission policies."""
    bank = ProceduralCardBank(build_reference_cards(), sanitize=True, deduplicate=True, freeze=True)
    fp_before = bank.fingerprint()

    budget = RolloutBudget(max_calls=8, max_tokens=2400)
    simulator = CounterfactualSimulator(budget=budget, harm_margin=0.03)
    adapter = TrajectoryLLMAdapter(simulator=simulator)
    featurizer = PairFeaturizer()

    all_queries = generate_task_queries(n_queries=n_train + n_cal + n_test, seed=seed)
    train_queries = all_queries[:n_train]
    cal_queries = all_queries[n_train : n_train + n_cal]
    test_queries = all_queries[n_train + n_cal :]

    train_examples = _collect_labeled_examples(
        train_queries, bank, simulator, featurizer, top_k=top_k, seeds=eval_seeds
    )
    cal_examples = _collect_exchangeable_query_pairs(
        cal_queries, bank, simulator, featurizer, top_k=top_k, seeds=eval_seeds, sample_seed=seed + 11
    )
    test_pair_examples = _collect_exchangeable_query_pairs(
        test_queries, bank, simulator, featurizer, top_k=top_k, seeds=eval_seeds, sample_seed=seed + 29
    )

    selector = TwoHeadSelector(
        input_dim=featurizer.input_dim,
        hidden_dim=16,
        huber_delta=0.14,
        lambda_harm=1.0,
        l2_reg=1e-3,
        seed=seed,
    )
    fit_summary = selector.fit(train_examples, epochs=epochs, learning_rate=0.08, momentum=0.85)

    calibrator = SplitConformalCalibrator()
    margins = calibrator.calibrate(selector, cal_examples, alpha=alpha)
    test_coverage = calibrator.evaluate_coverage(selector, test_pair_examples, margins)

    gate = RiskGatedMemoryGate(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        margins=margins,
        tau_u=tau_u,
        tau_h=tau_h,
        top_k=top_k,
        require_frozen_bank=True,
    )

    # Precompute baseline no-memory trajectories once per test query across eval_seeds.
    baseline_runs = {
        q.query_id: [simulator.simulate_rollout(q, None, seed=s, budget=budget) for s in eval_seeds]
        for q in test_queries
    }

    metrics_list: list[PolicyMetrics] = []
    spotlights: list[SpotlightCase] = []
    k_seeds = float(len(eval_seeds))

    # Cache decisions per query for spotlight comparison.
    top1_decisions = {}
    gated_decisions = {}

    for policy in POLICIES:
        admitted_count = 0
        reranked_count = 0
        total_acc = 0.0
        total_util = 0.0
        total_delta_u = 0.0
        total_harm = 0
        total_cost = 0.0

        for q in test_queries:
            decision = gate.select_by_policy(q.text, policy)
            if policy == "always-top-1":
                top1_decisions[q.query_id] = decision
            elif policy == "conformal-risk-gated":
                gated_decisions[q.query_id] = decision

            base_list = baseline_runs[q.query_id]
            mean_u0 = sum(r.utility_u for r in base_list) / k_seeds
            mean_y0 = sum(r.outcome_y for r in base_list) / k_seeds

            if decision.admitted_card is None:
                runs = base_list
            else:
                admitted_count += 1
                if decision.admitted_rank is not None and decision.admitted_rank > 1:
                    reranked_count += 1
                runs = [
                    simulator.simulate_rollout(q, decision.admitted_card, seed=s, budget=budget)
                    for s in eval_seeds
                ]

            mean_y = sum(r.outcome_y for r in runs) / k_seeds
            mean_u = sum(r.utility_u for r in runs) / k_seeds
            mean_c = sum(r.cost_c for r in runs) / k_seeds
            delta_u = mean_u - mean_u0

            harm_seeds = sum(
                1
                for r_m, r_0 in zip(runs, base_list)
                if (r_0.outcome_y > r_m.outcome_y) or ((r_m.utility_u - r_0.utility_u) < -simulator.harm_margin)
            )
            is_harm = (
                decision.admitted_card is not None
                and ((mean_y0 > mean_y) or (delta_u < -simulator.harm_margin) or (harm_seeds / k_seeds >= 0.5))
            )

            total_acc += mean_y
            total_util += mean_u
            total_delta_u += delta_u
            total_cost += mean_c
            if is_harm:
                total_harm += 1

        n_q = float(len(test_queries))
        metrics_list.append(
            PolicyMetrics(
                policy=policy,
                n_queries=len(test_queries),
                admission_rate=admitted_count / n_q,
                reranked_rate=reranked_count / n_q,
                accuracy=total_acc / n_q,
                mean_utility=total_util / n_q,
                mean_delta_utility=total_delta_u / n_q,
                directional_harm_rate=total_harm / n_q,
                mean_cost=total_cost / n_q,
            )
        )

    # Extract up to 3 illustrative deceptive cases where always-top-1 causes harm and risk-gating protects.
    for q in test_queries:
        if len(spotlights) >= 3:
            break
        d_top = top1_decisions[q.query_id]
        d_gate = gated_decisions[q.query_id]
        if not d_top.candidates or d_top.admitted_card is None:
            continue
        top_ev = d_top.candidates[0]
        lbl_top = simulator.label_pair(q, d_top.admitted_card, seeds=eval_seeds, budget=budget)
        if lbl_top.harm_h == 1 and top_ev.retrieved.lexical_score >= 0.30:
            if d_gate.admitted_card is None:
                gated_delta = 0.0
                gated_id = None
            else:
                lbl_gate = simulator.label_pair(q, d_gate.admitted_card, seeds=eval_seeds, budget=budget)
                gated_delta = lbl_gate.delta_u_bar
                gated_id = d_gate.admitted_card.card_id
            if gated_delta > lbl_top.delta_u_bar + 0.25:
                spotlights.append(
                    SpotlightCase(
                        query_id=q.query_id,
                        query_excerpt=q.text[:96] + ("..." if len(q.text) > 96 else ""),
                        top1_card_id=d_top.admitted_card.card_id,
                        top1_lexical_score=top_ev.retrieved.lexical_score,
                        top1_mu_hat=top_ev.mu_hat,
                        top1_p_hat=top_ev.p_hat,
                        top1_ucb_harm=top_ev.upper_harm_risk,
                        top1_delta_u=lbl_top.delta_u_bar,
                        gated_admitted_card_id=gated_id,
                        gated_delta_u=gated_delta,
                    )
                )

    fp_after = bank.fingerprint()
    return BenchmarkReport(
        bank_size=len(bank),
        bank_fingerprint_before=fp_before,
        bank_fingerprint_after=fp_after,
        fingerprint_invariant_holds=(fp_before == fp_after),
        active_adapter_provider=adapter.active_provider,
        fit_summary=fit_summary,
        margins=margins,
        test_coverage=test_coverage,
        policy_metrics=tuple(metrics_list),
        spotlights=tuple(spotlights),
    )


def format_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport as a human-readable ASCII summary table."""
    lines: list[str] = []
    lines.append("=" * 94)
    lines.append("Twin-Trajectory Memory Cache: Conformal Risk-Gated Selective Procedural Memory Benchmark")
    lines.append("=" * 94)
    lines.append(
        f"Frozen Card Bank  : {report.bank_size} cards | SHA-256={report.bank_fingerprint_after[:16]}... "
        f"| Invariant={report.fingerprint_invariant_holds}"
    )
    lines.append(
        f"Rollout Engine    : {report.active_adapter_provider} "
        f"| Selector Fit: loss {report.fit_summary.initial_loss:.4f} -> {report.fit_summary.final_loss:.4f} "
        f"({report.fit_summary.epochs} epochs)"
    )
    lines.append(
        f"Conformal Margins : q_U={report.margins.q_u:.4f}, q_H={report.margins.q_h:.4f} "
        f"(alpha={report.margins.alpha_u:.2f}, n_cal={report.margins.n_calibration})"
    )
    lines.append(
        f"Held-Out Coverage : utility={report.test_coverage.utility_coverage:.3f} "
        f"(target>={report.test_coverage.target_utility_coverage:.2f}) | "
        f"harm={report.test_coverage.harm_coverage:.3f} "
        f"(target>={report.test_coverage.target_harm_coverage:.2f})"
    )
    lines.append("-" * 94)
    header = (
        f"{'Policy':<23} {'Admit%':>8} {'Rerank%':>8} {'Acc Y(T)':>10} "
        f"{'Util U(T)':>11} {'Delta U':>10} {'Harm%':>9} {'Cost C':>8}"
    )
    lines.append(header)
    lines.append("-" * 94)
    for m in report.policy_metrics:
        lines.append(
            f"{m.policy:<23} "
            f"{100.0 * m.admission_rate:>7.1f}% "
            f"{100.0 * m.reranked_rate:>7.1f}% "
            f"{100.0 * m.accuracy:>9.2f}% "
            f"{m.mean_utility:>11.4f} "
            f"{m.mean_delta_utility:>+10.4f} "
            f"{100.0 * m.directional_harm_rate:>8.2f}% "
            f"{m.mean_cost:>8.3f}"
        )
    lines.append("-" * 94)

    if report.spotlights:
        lines.append("Deceptive High-Similarity Spotlights (Always-Top-1 vs Conformal-Risk-Gated):")
        for sp in report.spotlights:
            gated_label = sp.gated_admitted_card_id if sp.gated_admitted_card_id else "ABSTAIN (None)"
            lines.append(
                f"  [{sp.query_id}] {sp.query_excerpt}\n"
                f"    top-1={sp.top1_card_id} (lex={sp.top1_lexical_score:.2f}, mu_hat={sp.top1_mu_hat:+.3f}, "
                f"p_hat+q_H={sp.top1_ucb_harm:.3f}) -> Delta_U={sp.top1_delta_u:+.3f} "
                f"| risk-gated={gated_label} -> Delta_U={sp.gated_delta_u:+.3f}"
            )
        lines.append("=" * 94)

    return "\n".join(lines)


def report_to_dict(report: BenchmarkReport) -> dict[str, object]:
    """Serialize BenchmarkReport to a JSON-compatible dictionary."""
    return {
        "bank_size": report.bank_size,
        "bank_fingerprint_before": report.bank_fingerprint_before,
        "bank_fingerprint_after": report.bank_fingerprint_after,
        "fingerprint_invariant_holds": report.fingerprint_invariant_holds,
        "active_adapter_provider": report.active_adapter_provider,
        "fit_summary": {
            "epochs": report.fit_summary.epochs,
            "initial_loss": report.fit_summary.initial_loss,
            "final_loss": report.fit_summary.final_loss,
            "w_pos": report.fit_summary.w_pos,
            "w_neg": report.fit_summary.w_neg,
        },
        "margins": {
            "q_u": report.margins.q_u,
            "q_h": report.margins.q_h,
            "alpha_u": report.margins.alpha_u,
            "alpha_h": report.margins.alpha_h,
            "n_calibration": report.margins.n_calibration,
        },
        "test_coverage": {
            "n_examples": report.test_coverage.n_examples,
            "utility_coverage": report.test_coverage.utility_coverage,
            "harm_coverage": report.test_coverage.harm_coverage,
            "joint_coverage": report.test_coverage.joint_coverage,
        },
        "policies": [
            {
                "policy": m.policy,
                "n_queries": m.n_queries,
                "admission_rate": m.admission_rate,
                "reranked_rate": m.reranked_rate,
                "accuracy": m.accuracy,
                "mean_utility": m.mean_utility,
                "mean_delta_utility": m.mean_delta_utility,
                "directional_harm_rate": m.directional_harm_rate,
                "mean_cost": m.mean_cost,
            }
            for m in report.policy_metrics
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twin_memory_cache",
        description="Risk-Gated Selective Procedural Memory Admission via Matched Counterfactuals",
    )
    parser.add_argument("--train-queries", type=int, default=120, help="Number of training task queries.")
    parser.add_argument("--cal-queries", type=int, default=180, help="Number of split-conformal calibration queries.")
    parser.add_argument("--test-queries", type=int, default=180, help="Number of held-out benchmark test queries.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k candidate cards retrieved per query.")
    parser.add_argument("--alpha", type=float, default=0.10, help="Target miscoverage rate alpha in (0, 1).")
    parser.add_argument("--tau-u", type=float, default=0.02, help="Minimum conservative utility threshold tau_u.")
    parser.add_argument("--tau-h", type=float, default=0.35, help="Maximum conservative harm threshold tau_h.")
    parser.add_argument("--epochs", type=int, default=240, help="Gradient descent training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic seed.")
    parser.add_argument("--json", action="store_true", help="Emit benchmark report as formatted JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_benchmark(
        n_train=args.train_queries,
        n_cal=args.cal_queries,
        n_test=args.test_queries,
        top_k=args.top_k,
        alpha=args.alpha,
        tau_u=args.tau_u,
        tau_h=args.tau_h,
        epochs=args.epochs,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(report_to_dict(report), indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
