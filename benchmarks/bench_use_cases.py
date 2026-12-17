"""Offline latency, memory, scaling, and solution-quality benchmarks for practical use cases."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

from twin_memory_cache.calibration import RiskGatedMemoryGate, SplitConformalCalibrator
from twin_memory_cache.cards import ProceduralCardBank
from twin_memory_cache.counterfactual import CounterfactualSimulator, RolloutBudget
from twin_memory_cache.selector import PairFeaturizer, TwoHeadSelector

from use_cases._common import (
    collect_exchangeable_examples,
    collect_training_examples,
    evaluate_policy_stream,
    precompute_baseline_rollouts,
    require_int,
    require_non_negative_int,
    require_positive_int,
)
from use_cases.distribution_shift_guard import (
    SLUG as SHIFT_SLUG,
    default_cloud_ci_cards,
    evaluate_shift_recalibration,
    generate_regime_queries,
)
from use_cases.incident_runbook_admission import (
    SLUG as INCIDENT_SLUG,
    build_sre_runbook_bank,
    generate_sre_incidents,
)
from use_cases.policy_risk_frontier import (
    SLUG as FRONTIER_SLUG,
    OperatingProfile,
    default_data_pipeline_cards,
    default_operating_profiles,
    evaluate_operating_frontier,
    generate_pipeline_queries,
)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _measure_callable(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int = 1,
    measure_memory: bool = True,
) -> dict[str, float]:
    """Measure wall-clock latency via perf_counter() and optional peak memory via a separate tracemalloc pass."""
    for _ in range(warmup):
        fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(dt_ms, 1e-6))

    ordered = sorted(samples_ms)
    mean_ms = sum(ordered) / float(len(ordered))
    p50_ms = _percentile(ordered, 0.50)
    p95_ms = max(p50_ms, _percentile(ordered, 0.95))
    ops_per_sec = 1000.0 / mean_ms

    result: dict[str, float] = {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }
    if measure_memory:
        # Measure peak Python memory in an isolated pass so tracemalloc does not distort wall-clock latency.
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        current_before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        delta_peak = peak_bytes - current_before if was_tracing else peak_bytes
        result["peak_memory_kb"] = round(max(delta_peak / 1024.0, 1e-3), 2)
    return result


def _benchmark_incident_runbook_admission(
    *,
    runs: int,
    warmup: int,
    seed: int,
) -> dict[str, Any]:
    """Benchmark online SRE runbook risk-gated admission vs naive top-1 lexical retrieval and batch scaling."""
    budget = RolloutBudget(max_calls=8, max_tokens=2400)
    eval_seeds = (0, 1, 2, 3, 4)
    top_k = 5
    alpha = 0.10
    tau_u = 0.02
    tau_h = 0.35

    bank, hygiene = build_sre_runbook_bank()
    simulator = CounterfactualSimulator(budget=budget, harm_margin=0.03)
    featurizer = PairFeaturizer()

    all_incidents = generate_sre_incidents(n_incidents=72 + 130 + 110, seed=seed)
    train_q = all_incidents[:72]
    cal_q = all_incidents[72:202]
    test_q = all_incidents[202:]

    train_ex = collect_training_examples(
        train_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, budget=budget
    )
    cal_ex = collect_exchangeable_examples(
        cal_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 13, budget=budget
    )
    test_pair_ex = collect_exchangeable_examples(
        test_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 31, budget=budget
    )

    selector = TwoHeadSelector(
        input_dim=featurizer.input_dim,
        hidden_dim=12,
        huber_delta=0.14,
        lambda_harm=1.0,
        l2_reg=1e-3,
        seed=seed,
    )
    selector.fit(train_ex, epochs=180, learning_rate=0.08, momentum=0.85)

    calibrator = SplitConformalCalibrator()
    margins = calibrator.calibrate(selector, cal_ex, alpha=alpha)
    coverage = calibrator.evaluate_coverage(selector, test_pair_ex, margins)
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

    test_texts = tuple(q.text for q in test_q)

    def run_risk_gated_batch() -> int:
        admitted = 0
        for text in test_texts:
            if gate.select(text).admitted_card is not None:
                admitted += 1
        return admitted

    def run_naive_top1_baseline() -> int:
        admitted = 0
        for text in test_texts:
            if bank.retrieve(text, top_k=1):
                admitted += 1
        return admitted

    sol_stats = _measure_callable(run_risk_gated_batch, runs=runs, warmup=warmup, measure_memory=True)
    base_stats = _measure_callable(run_naive_top1_baseline, runs=runs, warmup=warmup, measure_memory=False)

    # Multi-scale serving benchmark across 55, 110, and 220 incidents.
    scale_texts = tuple(q.text for q in generate_sre_incidents(n_incidents=220, seed=seed + 500))
    scaling: list[dict[str, Any]] = []
    scale_runs = max(1, min(runs, 2))
    scale_warmup = min(warmup, 1)
    for batch_n in (55, 110, 220):
        subset = scale_texts[:batch_n]
        st = _measure_callable(
            lambda s=subset: [gate.select(t).admitted_card for t in s],  # type: ignore[misc]
            runs=scale_runs,
            warmup=scale_warmup,
            measure_memory=False,
        )
        scaling.append(
            {
                "batch_queries": batch_n,
                "mean_ms": st["mean_ms"],
                "ms_per_query": round(st["mean_ms"] / float(batch_n), 4),
            }
        )

    baseline_runs = precompute_baseline_rollouts(test_q, simulator, eval_seeds=eval_seeds, budget=budget)
    no_mem = evaluate_policy_stream(
        test_q, gate, simulator, policy="no-memory", eval_seeds=eval_seeds, baseline_runs=baseline_runs, budget=budget
    )
    top1 = evaluate_policy_stream(
        test_q, gate, simulator, policy="always-top-1", eval_seeds=eval_seeds, baseline_runs=baseline_runs, budget=budget
    )
    uncal = evaluate_policy_stream(
        test_q,
        gate,
        simulator,
        policy="uncalibrated-utility",
        eval_seeds=eval_seeds,
        baseline_runs=baseline_runs,
        budget=budget,
    )
    gated = evaluate_policy_stream(
        test_q,
        gate,
        simulator,
        policy="conformal-risk-gated",
        eval_seeds=eval_seeds,
        baseline_runs=baseline_runs,
        budget=budget,
    )

    return {
        "slug": INCIDENT_SLUG,
        "workload": f"Online risk-gated admission across {len(test_texts)} SRE incidents (top_k={top_k})",
        "baseline_workload": f"Naive top-1 TF-IDF lexical retrieval across {len(test_texts)} SRE incidents",
        "runs": runs,
        **sol_stats,
        "queries_per_sec": round(len(test_texts) / (sol_stats["mean_ms"] / 1000.0), 2),
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "overhead_ratio_vs_baseline": round(sol_stats["mean_ms"] / base_stats["mean_ms"], 3),
        "scaling": scaling,
        "quality_metrics": {
            "risk_gated_harm_rate": gated["directional_harm_rate"],
            "always_top1_harm_rate": top1["directional_harm_rate"],
            "uncalibrated_harm_rate": uncal["directional_harm_rate"],
            "harm_reduction_vs_top1": round(top1["directional_harm_rate"] - gated["directional_harm_rate"], 6),
            "risk_gated_accuracy": gated["accuracy"],
            "no_memory_accuracy": no_mem["accuracy"],
            "always_top1_accuracy": top1["accuracy"],
            "risk_gated_delta_u": gated["mean_delta_u"],
            "always_top1_delta_u": top1["mean_delta_u"],
            "risk_gated_reranked_rate": gated["reranked_rate"],
            "deduplicated_bank_size": hygiene["deduplicated_bank_size"],
            "duplicates_removed": hygiene["duplicates_removed"],
            "secrets_redacted": hygiene["secrets_redacted"],
            "injections_stripped": hygiene["injections_stripped"],
            "utility_coverage": round(coverage.utility_coverage, 6),
            "harm_coverage": round(coverage.harm_coverage, 6),
        },
    }


def _benchmark_policy_risk_frontier(
    *,
    runs: int,
    warmup: int,
    seed: int,
) -> dict[str, Any]:
    """Benchmark 5-profile split-conformal calibration + gating frontier vs uncalibrated threshold sweep."""
    budget = RolloutBudget(max_calls=8, max_tokens=2400)
    eval_seeds = (0, 1, 2, 3, 4)
    top_k = 4
    max_harm_rate = 0.02

    bank = ProceduralCardBank(default_data_pipeline_cards(), sanitize=True, deduplicate=True, freeze=True)
    simulator = CounterfactualSimulator(budget=budget, harm_margin=0.03)
    featurizer = PairFeaturizer()
    profiles = default_operating_profiles()

    all_q = generate_pipeline_queries(n_queries=72 + 120 + 80 + 100, seed=seed)
    train_q = all_q[:72]
    cal_q = all_q[72:192]
    val_q = all_q[192:272]
    test_q = all_q[272:]

    train_ex = collect_training_examples(
        train_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, budget=budget
    )
    cal_ex = collect_exchangeable_examples(
        cal_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 17, budget=budget
    )
    test_pair_ex = collect_exchangeable_examples(
        test_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 37, budget=budget
    )

    selector = TwoHeadSelector(
        input_dim=featurizer.input_dim,
        hidden_dim=12,
        huber_delta=0.14,
        lambda_harm=1.0,
        l2_reg=1e-3,
        seed=seed,
    )
    selector.fit(train_ex, epochs=180, learning_rate=0.08, momentum=0.85)

    calibrator = SplitConformalCalibrator()
    val_texts = tuple(q.text for q in val_q)

    def run_conformal_frontier_sweep() -> int:
        total_admitted = 0
        for prof in profiles:
            margins = calibrator.calibrate(selector, cal_ex, alpha=prof.alpha)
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
            for text in val_texts:
                if gate.select(text).admitted_card is not None:
                    total_admitted += 1
        return total_admitted

    def run_uncalibrated_sweep_baseline() -> int:
        # Fair baseline: same 5-threshold sweep scoring candidates directly without conformal calibration.
        total_admitted = 0
        for prof in profiles:
            for text in val_texts:
                retrieved = bank.retrieve(text, top_k=top_k)
                best_mu = None
                for rc in retrieved:
                    pred = selector.predict(text, rc, featurizer, bank=bank)
                    if pred.mu_hat > prof.tau_u and (best_mu is None or pred.mu_hat > best_mu):
                        best_mu = pred.mu_hat
                if best_mu is not None:
                    total_admitted += 1
        return total_admitted

    sol_stats = _measure_callable(run_conformal_frontier_sweep, runs=runs, warmup=warmup, measure_memory=True)
    base_stats = _measure_callable(run_uncalibrated_sweep_baseline, runs=runs, warmup=warmup, measure_memory=False)

    # Multi-scale sweep across 1, 3, and 5 operating profiles from the active frontier.
    scaling: list[dict[str, Any]] = []
    scale_runs = max(1, min(runs, 2))
    scale_warmup = min(warmup, 1)
    for n_prof in (1, 3, 5):
        prof_slice = profiles[:n_prof]

        def _sweep_slice(ps: Sequence[OperatingProfile] = prof_slice) -> int:
            cnt = 0
            for p in ps:
                m = calibrator.calibrate(selector, cal_ex, alpha=p.alpha)
                g = RiskGatedMemoryGate(
                    bank=bank,
                    selector=selector,
                    featurizer=featurizer,
                    margins=m,
                    tau_u=p.tau_u,
                    tau_h=p.tau_h,
                    top_k=top_k,
                )
                for txt in val_texts:
                    if g.select(txt).admitted_card is not None:
                        cnt += 1
            return cnt

        st = _measure_callable(
            _sweep_slice,
            runs=scale_runs,
            warmup=scale_warmup,
            measure_memory=False,
        )
        scaling.append(
            {
                "profiles_count": n_prof,
                "mean_ms": st["mean_ms"],
                "ms_per_profile": round(st["mean_ms"] / float(n_prof), 4),
            }
        )

    val_baseline_runs = precompute_baseline_rollouts(val_q, simulator, eval_seeds=eval_seeds, budget=budget)
    test_baseline_runs = precompute_baseline_rollouts(test_q, simulator, eval_seeds=eval_seeds, budget=budget)
    frontier_res = evaluate_operating_frontier(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        simulator=simulator,
        cal_examples=cal_ex,
        test_pair_examples=test_pair_ex,
        test_queries=test_q,
        baseline_runs=test_baseline_runs,
        val_queries=val_q,
        val_baseline_runs=val_baseline_runs,
        profiles=profiles,
        max_harm_rate=max_harm_rate,
        top_k=top_k,
        eval_seeds=eval_seeds,
        budget=budget,
    )
    selected = frontier_res["selected_profile"]
    top1 = frontier_res["baselines"]["always-top-1"]
    uncal = frontier_res["baselines"]["uncalibrated-utility"]
    ablation = frontier_res["harm_gate_ablation"]

    return {
        "slug": FRONTIER_SLUG,
        "workload": f"Split-conformal calibration + validation sweep across {len(profiles)} profiles x {len(val_texts)} queries",
        "baseline_workload": f"Uncalibrated utility threshold sweep across {len(profiles)} profiles x {len(val_texts)} queries",
        "runs": runs,
        **sol_stats,
        "queries_per_sec": round((len(profiles) * len(val_texts)) / (sol_stats["mean_ms"] / 1000.0), 2),
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "overhead_ratio_vs_baseline": round(sol_stats["mean_ms"] / base_stats["mean_ms"], 3),
        "scaling": scaling,
        "quality_metrics": {
            "selected_profile_name": selected["name"],
            "selected_harm_rate": selected["directional_harm_rate"],
            "always_top1_harm_rate": top1["directional_harm_rate"],
            "uncalibrated_harm_rate": uncal["directional_harm_rate"],
            "selected_delta_u": selected["mean_delta_u"],
            "selected_accuracy": selected["accuracy"],
            "harm_reduction_vs_top1": round(top1["directional_harm_rate"] - selected["directional_harm_rate"], 6),
            "harm_gate_only_blocks": ablation["harm_gate_only_blocks"],
            "harm_gate_active_reduction": ablation["harm_gate_active_reduction"],
            "profiles_evaluated": len(profiles),
            "compliant_profile_count": frontier_res["compliant_profile_count"],
            "monotone_margins_verified": frontier_res["monotone_margins_verified"],
            "small_sample_safe_abstention": frontier_res["small_sample_guard"]["safe_abstention_verified"],
            "separate_holdout_verified": frontier_res["separate_holdout_verified"],
        },
    }


def _benchmark_distribution_shift_guard(
    *,
    runs: int,
    warmup: int,
    seed: int,
) -> dict[str, Any]:
    """Benchmark canary coverage drift check + conformal recalibration + shifted-stream admission."""
    budget = RolloutBudget(max_calls=8, max_tokens=2400)
    eval_seeds = (0, 1, 2, 3, 4)
    top_k = 4
    alpha = 0.10
    tau_u = -0.05
    tau_h = 0.45
    drift_tolerance = 0.03

    bank = ProceduralCardBank(default_cloud_ci_cards(), sanitize=True, deduplicate=True, freeze=True)
    simulator = CounterfactualSimulator(budget=budget, harm_margin=0.03)
    featurizer = PairFeaturizer()

    nom_amb = 0.02
    nom_rem = 1.0 - nom_amb
    shift_amb = 0.55
    shift_rem = 1.0 - shift_amb

    train_q = generate_regime_queries(
        72,
        safe_weight=0.42 * nom_rem,
        shortcut_weight=0.33 * nom_rem,
        deceptive_weight=0.25 * nom_rem,
        ambiguous_weight=nom_amb,
        prefix="nom-tr",
        seed=seed,
    )
    nom_cal_q = generate_regime_queries(
        140,
        safe_weight=0.45 * nom_rem,
        shortcut_weight=0.35 * nom_rem,
        deceptive_weight=0.20 * nom_rem,
        ambiguous_weight=nom_amb,
        prefix="nom-cal",
        seed=seed + 101,
    )
    canary_q = generate_regime_queries(
        180,
        safe_weight=0.60 * shift_rem,
        deceptive_weight=0.40 * shift_rem,
        ambiguous_weight=shift_amb,
        prefix="shf-can",
        seed=seed + 202,
    )
    test_q = generate_regime_queries(
        120,
        safe_weight=0.60 * shift_rem,
        deceptive_weight=0.40 * shift_rem,
        ambiguous_weight=shift_amb,
        prefix="shf-tst",
        seed=seed + 303,
    )

    train_ex = collect_training_examples(
        train_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, budget=budget
    )
    nom_cal_ex = collect_exchangeable_examples(
        nom_cal_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 19, budget=budget
    )
    canary_ex = collect_exchangeable_examples(
        canary_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 41, budget=budget
    )
    eval_pair_ex = collect_exchangeable_examples(
        test_q, bank, simulator, featurizer, top_k=top_k, eval_seeds=eval_seeds, sample_seed=seed + 59, budget=budget
    )

    selector = TwoHeadSelector(
        input_dim=featurizer.input_dim,
        hidden_dim=12,
        huber_delta=0.14,
        lambda_harm=1.0,
        l2_reg=1e-3,
        seed=seed,
    )
    selector.fit(train_ex, epochs=190, learning_rate=0.08, momentum=0.85)

    calibrator = SplitConformalCalibrator()
    stale_margins = calibrator.calibrate(selector, nom_cal_ex, alpha=alpha)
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

    test_texts = tuple(q.text for q in test_q)

    def run_drift_check_and_recalibrated_serving() -> int:
        cov = calibrator.evaluate_coverage(selector, canary_ex, stale_margins)
        deficit = max(0.0, (1.0 - alpha) - min(cov.utility_coverage, cov.harm_coverage))
        active_margins = (
            calibrator.calibrate(selector, canary_ex, alpha=alpha)
            if deficit > drift_tolerance
            else stale_margins
        )
        active_gate = RiskGatedMemoryGate(
            bank=bank,
            selector=selector,
            featurizer=featurizer,
            margins=active_margins,
            tau_u=tau_u,
            tau_h=tau_h,
            top_k=top_k,
            require_frozen_bank=True,
        )
        admitted = 0
        for txt in test_texts:
            if active_gate.select(txt).admitted_card is not None:
                admitted += 1
        return admitted

    def run_stale_gate_baseline() -> int:
        admitted = 0
        for txt in test_texts:
            if stale_gate.select(txt).admitted_card is not None:
                admitted += 1
        return admitted

    sol_stats = _measure_callable(
        run_drift_check_and_recalibrated_serving, runs=runs, warmup=warmup, measure_memory=True
    )
    base_stats = _measure_callable(run_stale_gate_baseline, runs=runs, warmup=warmup, measure_memory=False)

    # Multi-scale recalibration overhead across canary window sizes 60, 120, 180.
    scaling: list[dict[str, Any]] = []
    scale_runs = max(1, min(runs, 3))
    scale_warmup = min(warmup, 1)
    for n_can in (60, 120, 180):
        can_slice = canary_ex[:n_can]

        def _recal_only(cs=can_slice) -> tuple[float, float]:  # type: ignore[no-untyped-def]
            calibrator.evaluate_coverage(selector, cs, stale_margins)
            m = calibrator.calibrate(selector, cs, alpha=alpha)
            return m.q_u, m.q_h

        st = _measure_callable(
            _recal_only,
            runs=scale_runs,
            warmup=scale_warmup,
            measure_memory=False,
        )
        scaling.append(
            {
                "canary_size": n_can,
                "recalibration_only_mean_ms": st["mean_ms"],
            }
        )

    baseline_runs = precompute_baseline_rollouts(test_q, simulator, eval_seeds=eval_seeds, budget=budget)
    shift_res = evaluate_shift_recalibration(
        bank=bank,
        selector=selector,
        featurizer=featurizer,
        simulator=simulator,
        nominal_cal_examples=nom_cal_ex,
        shifted_canary_examples=canary_ex,
        shifted_eval_pair_examples=eval_pair_ex,
        shifted_test_queries=test_q,
        shifted_baseline_runs=baseline_runs,
        alpha=alpha,
        tau_u=tau_u,
        tau_h=tau_h,
        top_k=top_k,
        drift_tolerance=drift_tolerance,
        eval_seeds=eval_seeds,
        budget=budget,
    )
    policies = shift_res["policies"]
    cov = shift_res["heldout_coverage"]

    return {
        "slug": SHIFT_SLUG,
        "workload": f"Canary coverage audit ({len(canary_ex)}) + recalibration + serving ({len(test_texts)} shifted queries)",
        "baseline_workload": f"Stale-margin risk-gated serving without recalibration ({len(test_texts)} shifted queries)",
        "runs": runs,
        **sol_stats,
        "queries_per_sec": round(len(test_texts) / (sol_stats["mean_ms"] / 1000.0), 2),
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "overhead_ratio_vs_baseline": round(sol_stats["mean_ms"] / base_stats["mean_ms"], 3),
        "scaling": scaling,
        "quality_metrics": {
            "stale_gate_harm_rate": policies["stale-conformal-gate"]["directional_harm_rate"],
            "recalibrated_gate_harm_rate": policies["recalibrated-conformal-gate"]["directional_harm_rate"],
            "harm_reduction_vs_stale": round(
                policies["stale-conformal-gate"]["directional_harm_rate"]
                - policies["recalibrated-conformal-gate"]["directional_harm_rate"],
                6,
            ),
            "stale_gate_accuracy": policies["stale-conformal-gate"]["accuracy"],
            "recalibrated_gate_accuracy": policies["recalibrated-conformal-gate"]["accuracy"],
            "recalibrated_gate_delta_u": policies["recalibrated-conformal-gate"]["mean_delta_u"],
            "always_top1_harm_rate": policies["always-top-1"]["directional_harm_rate"],
            "recalibration_triggered": shift_res["drift_monitor"]["recalibration_triggered"],
            "canary_coverage_deficit": shift_res["drift_monitor"]["coverage_deficit"],
            "stale_heldout_utility_coverage": cov["stale_utility_coverage"],
            "recalibrated_heldout_utility_coverage": cov["recalibrated_utility_coverage"],
            "stale_heldout_harm_coverage": cov["stale_harm_coverage"],
            "recalibrated_heldout_harm_coverage": cov["recalibrated_harm_coverage"],
        },
    }


def run_all_benchmarks(
    *,
    runs: int = 5,
    warmup: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute offline benchmarks for all three practical use cases."""
    require_positive_int(runs, "runs")
    require_non_negative_int(warmup, "warmup")
    require_int(seed, "seed")

    entries = [
        _benchmark_incident_runbook_admission(runs=runs, warmup=warmup, seed=seed),
        _benchmark_policy_risk_frontier(runs=runs, warmup=warmup, seed=seed),
        _benchmark_distribution_shift_guard(runs=runs, warmup=warmup, seed=seed),
    ]
    return {
        "seed": seed,
        "runs": runs,
        "warmup": warmup,
        "benchmarks": entries,
    }


def _format_table(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 100)
    lines.append(
        f"Twin-Trajectory Memory Cache: Offline Use-Case Benchmarks (runs={payload['runs']}, seed={payload['seed']})"
    )
    lines.append("=" * 100)
    header = (
        f"{'Use Case':<28} {'Mean(ms)':>10} {'P50(ms)':>10} {'P95(ms)':>10} "
        f"{'Ops/s':>9} {'Peak(KB)':>10} {'Base(ms)':>10} {'Ratio':>7}"
    )
    lines.append(header)
    lines.append("-" * 100)
    for b in payload["benchmarks"]:
        lines.append(
            f"{b['slug']:<28} "
            f"{b['mean_ms']:>10.2f} "
            f"{b['p50_ms']:>10.2f} "
            f"{b['p95_ms']:>10.2f} "
            f"{b['ops_per_sec']:>9.2f} "
            f"{b['peak_memory_kb']:>10.2f} "
            f"{b['baseline_mean_ms']:>10.2f} "
            f"{b['overhead_ratio_vs_baseline']:>6.2f}x"
        )
    lines.append("-" * 100)
    for b in payload["benchmarks"]:
        lines.append(f"[{b['slug']}] {b['workload']}")
        qm = b["quality_metrics"]
        summary_pairs = ", ".join(f"{k}={v}" for k, v in list(qm.items())[:6])
        lines.append(f"  Quality: {summary_pairs}")
    lines.append("=" * 100)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run reproducible offline latency, memory, and quality benchmarks for all use cases.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Measured timing iterations per use case (default: 5).")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed warmup iterations per use case (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic master seed (default: 42).")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON benchmark report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs <= 0:
        parser.error("--runs must be a positive integer.")
    if args.warmup < 0:
        parser.error("--warmup must be a non-negative integer.")
    payload = run_all_benchmarks(runs=args.runs, warmup=args.warmup, seed=args.seed)
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(_format_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
