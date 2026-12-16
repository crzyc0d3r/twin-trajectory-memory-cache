"""Split-conformal quantile calibration and dual-threshold risk-gated test-time admission."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .cards import FrozenBankError, ProceduralCard, ProceduralCardBank, RetrievedCard
from .selector import PairFeaturizer, TrainingExample, TwoHeadSelector


@dataclass(frozen=True)
class ConformalMargins:
    """Calibrated one-sided split-conformal quantiles q_U and q_H."""

    q_u: float
    q_h: float
    alpha_u: float
    alpha_h: float
    n_calibration: int
    quantile_level_u: float
    quantile_level_h: float


@dataclass(frozen=True)
class CoverageReport:
    """Empirical coverage of calibrated one-sided utility and harm bounds on held-out pairs."""

    n_examples: int
    utility_coverage: float
    harm_coverage: float
    joint_coverage: float
    target_utility_coverage: float
    target_harm_coverage: float


@dataclass(frozen=True)
class CandidateEvaluation:
    """Selector predictions and conformal bounds for a single retrieved procedural card."""

    retrieved: RetrievedCard
    mu_hat: float
    p_hat: float
    conservative_utility: float
    upper_harm_risk: float
    passes_utility_gate: bool
    passes_harm_gate: bool
    eligible: bool


@dataclass(frozen=True)
class AdmissionDecision:
    """Test-time memory admission output choosing at most one card or abstaining (None)."""

    policy_name: str
    admitted_card: ProceduralCard | None
    admitted_rank: int | None
    candidates: tuple[CandidateEvaluation, ...]


def conformal_quantile(scores: Sequence[float], alpha: float) -> tuple[float, float]:
    """Compute finite-sample split-conformal quantile at level ceil((n + 1) * (1 - alpha)) / n.

    Returns (quantile_value, quantile_level). If ceil((n + 1) * (1 - alpha)) > n, returns (inf, level).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("Conformal miscoverage rate alpha must lie strictly in (0.0, 1.0).")
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty calibration scores.")

    k = math.ceil((n + 1) * (1.0 - alpha))
    level = k / float(n)
    if k > n:
        return float("inf"), level
    ordered = sorted(float(s) for s in scores)
    idx = max(0, k - 1)
    return ordered[idx], level


class SplitConformalCalibrator:
    """Calibrates q_U = Q_{1-alpha}(max(0, mu_hat - Delta_U_bar)) and q_H = Q_{1-alpha}(max(0, H - p_hat))."""

    def calibrate(
        self,
        selector: TwoHeadSelector,
        calibration_examples: Sequence[TrainingExample],
        alpha: float = 0.10,
        *,
        alpha_u: float | None = None,
        alpha_h: float | None = None,
    ) -> ConformalMargins:
        """Compute one-sided conformal uncertainty margins q_U and q_H on held-out calibration pairs."""
        if not calibration_examples:
            raise ValueError("calibration_examples must be non-empty.")

        eff_alpha_u = alpha if alpha_u is None else alpha_u
        eff_alpha_h = alpha if alpha_h is None else alpha_h

        utility_scores: list[float] = []
        harm_scores: list[float] = []

        for ex in calibration_examples:
            pred = selector.predict_features(ex.features)
            s_u = max(0.0, pred.mu_hat - ex.delta_u_bar)
            s_h = max(0.0, float(ex.harm_h) - pred.p_hat)
            utility_scores.append(s_u)
            harm_scores.append(s_h)

        q_u, level_u = conformal_quantile(utility_scores, eff_alpha_u)
        q_h, level_h = conformal_quantile(harm_scores, eff_alpha_h)

        return ConformalMargins(
            q_u=q_u,
            q_h=q_h,
            alpha_u=eff_alpha_u,
            alpha_h=eff_alpha_h,
            n_calibration=len(calibration_examples),
            quantile_level_u=level_u,
            quantile_level_h=level_h,
        )

    def evaluate_coverage(
        self,
        selector: TwoHeadSelector,
        examples: Sequence[TrainingExample],
        margins: ConformalMargins,
    ) -> CoverageReport:
        """Verify empirical one-sided conformal coverage on held-out exchangeable examples."""
        if not examples:
            raise ValueError("examples must be non-empty.")

        u_covered = 0
        h_covered = 0
        both_covered = 0

        for ex in examples:
            pred = selector.predict_features(ex.features)
            s_u = max(0.0, pred.mu_hat - ex.delta_u_bar)
            s_h = max(0.0, float(ex.harm_h) - pred.p_hat)
            ok_u = s_u <= margins.q_u + 1e-12
            ok_h = s_h <= margins.q_h + 1e-12
            if ok_u:
                u_covered += 1
            if ok_h:
                h_covered += 1
            if ok_u and ok_h:
                both_covered += 1

        n = float(len(examples))
        return CoverageReport(
            n_examples=len(examples),
            utility_coverage=u_covered / n,
            harm_coverage=h_covered / n,
            joint_coverage=both_covered / n,
            target_utility_coverage=1.0 - margins.alpha_u,
            target_harm_coverage=1.0 - margins.alpha_h,
        )


class RiskGatedMemoryGate:
    """Dual-threshold conformal risk-gated inference selector over a frozen ProceduralCardBank."""

    def __init__(
        self,
        bank: ProceduralCardBank,
        selector: TwoHeadSelector,
        featurizer: PairFeaturizer,
        margins: ConformalMargins,
        *,
        tau_u: float = 0.02,
        tau_h: float = 0.35,
        top_k: int = 5,
        require_frozen_bank: bool = True,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not (0.0 <= tau_h <= 1.0):
            raise ValueError("tau_h must lie in [0.0, 1.0].")
        if require_frozen_bank and not bank.is_frozen:
            raise FrozenBankError("RiskGatedMemoryGate requires a frozen ProceduralCardBank at test time.")

        self.bank = bank
        self.selector = selector
        self.featurizer = featurizer
        self.margins = margins
        self.tau_u = tau_u
        self.tau_h = tau_h
        self.top_k = top_k
        self.require_frozen_bank = require_frozen_bank

    def _evaluate_candidates(self, query_text: str) -> tuple[CandidateEvaluation, ...]:
        if self.require_frozen_bank and not self.bank.is_frozen:
            raise FrozenBankError("ProceduralCardBank must remain frozen during test-time inference.")

        retrieved_cards = self.bank.retrieve(query_text, top_k=self.top_k)
        evaluations: list[CandidateEvaluation] = []
        for rc in retrieved_cards:
            pred = self.selector.predict(query_text, rc, self.featurizer, bank=self.bank)
            lcb_u = pred.mu_hat - self.margins.q_u
            ucb_h = pred.p_hat + self.margins.q_h
            pass_u = lcb_u > self.tau_u
            pass_h = ucb_h <= self.tau_h
            evaluations.append(
                CandidateEvaluation(
                    retrieved=rc,
                    mu_hat=pred.mu_hat,
                    p_hat=pred.p_hat,
                    conservative_utility=lcb_u,
                    upper_harm_risk=ucb_h,
                    passes_utility_gate=pass_u,
                    passes_harm_gate=pass_h,
                    eligible=(pass_u and pass_h),
                )
            )
        return tuple(evaluations)

    def select(self, query_text: str) -> AdmissionDecision:
        """Admit at most one card maximizing mu_hat - q_U subject to mu_hat - q_U > tau_u and p_hat + q_H <= tau_h."""
        candidates = self._evaluate_candidates(query_text)
        eligible = [ev for ev in candidates if ev.eligible]
        if not eligible:
            return AdmissionDecision(
                policy_name="conformal-risk-gated",
                admitted_card=None,
                admitted_rank=None,
                candidates=candidates,
            )

        best = max(
            eligible,
            key=lambda ev: (
                ev.conservative_utility,
                -ev.upper_harm_risk,
                ev.retrieved.lexical_score,
                ev.retrieved.card.card_id,
            ),
        )
        return AdmissionDecision(
            policy_name="conformal-risk-gated",
            admitted_card=best.retrieved.card,
            admitted_rank=best.retrieved.rank,
            candidates=candidates,
        )

    def select_by_policy(self, query_text: str, policy: str) -> AdmissionDecision:
        """Evaluate a query under 'no-memory', 'always-top-1', 'uncalibrated-utility', or 'conformal-risk-gated'."""
        if policy == "conformal-risk-gated":
            return self.select(query_text)

        candidates = self._evaluate_candidates(query_text)
        if policy == "no-memory":
            return AdmissionDecision(
                policy_name="no-memory",
                admitted_card=None,
                admitted_rank=None,
                candidates=candidates,
            )

        if policy == "always-top-1":
            if not candidates:
                return AdmissionDecision(
                    policy_name="always-top-1",
                    admitted_card=None,
                    admitted_rank=None,
                    candidates=candidates,
                )
            top = candidates[0]
            return AdmissionDecision(
                policy_name="always-top-1",
                admitted_card=top.retrieved.card,
                admitted_rank=top.retrieved.rank,
                candidates=candidates,
            )

        if policy == "uncalibrated-utility":
            positive = [ev for ev in candidates if ev.mu_hat > self.tau_u]
            if not positive:
                return AdmissionDecision(
                    policy_name="uncalibrated-utility",
                    admitted_card=None,
                    admitted_rank=None,
                    candidates=candidates,
                )
            best_raw = max(
                positive,
                key=lambda ev: (ev.mu_hat, ev.retrieved.lexical_score, ev.retrieved.card.card_id),
            )
            return AdmissionDecision(
                policy_name="uncalibrated-utility",
                admitted_card=best_raw.retrieved.card,
                admitted_rank=best_raw.retrieved.rank,
                candidates=candidates,
            )

        raise ValueError(f"Unknown memory admission policy '{policy}'.")
