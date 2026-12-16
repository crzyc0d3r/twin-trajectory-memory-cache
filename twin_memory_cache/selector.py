"""Pure-Python two-head utility and directional-harm selector with analytical backpropagation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .cards import (
    FIELD_NAMES,
    ProceduralCard,
    ProceduralCardBank,
    RetrievedCard,
    _l2_normalize,
    _term_frequencies,
    sparse_cosine,
    tokenize,
)
from .counterfactual import MatchedCounterfactualLabel, analyze_constraint_alignment


FEATURE_NAMES: tuple[str, ...] = (
    "lexical_score",
    "sim_trigger",
    "sim_strategy",
    "sim_preconditions",
    "sim_pitfalls",
    "sim_verification",
    "trigger_overlap",
    "strategy_overlap",
    "precondition_recall",
    "pitfall_hazard",
    "verification_overlap",
    "conflict_flag",
    "negation_flag",
    "any_hard_conflict",
    "safety_margin",
    "deceptive_lure_product",
    "conflict_lure_product",
    "validated_match_product",
    "ambiguity_exposure",
    "topical_vs_precondition_gap",
    "query_specificity",
    "rank_reciprocal",
)


@dataclass(frozen=True)
class TrainingExample:
    """Featurized (query, card) example labeled with counterfactual Delta_U_bar and binary harm H_{xm}."""

    features: tuple[float, ...]
    delta_u_bar: float
    harm_h: int
    query_id: str = ""
    card_id: str = ""

    def __post_init__(self) -> None:
        if self.harm_h not in (0, 1):
            raise ValueError("harm_h must be binary 0 or 1.")


@dataclass(frozen=True)
class SelectorPrediction:
    """Point estimates from the two-head selector before conformal risk margins."""

    mu_hat: float
    p_hat: float
    harm_logit: float


@dataclass
class SelectorGradients:
    """Analytical parameter gradients for the two-head MLP/linear selector."""

    dW1: list[list[float]]
    db1: list[float]
    dw_mu: list[float]
    dv_mu: list[float]
    db_mu: float
    dw_h: list[float]
    dv_h: list[float]
    db_h: float


@dataclass(frozen=True)
class FitSummary:
    """Training diagnostics recorded across gradient descent epochs."""

    epochs: int
    initial_loss: float
    final_loss: float
    w_pos: float
    w_neg: float


def stable_sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid sigma(z)."""
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def stable_softplus(z: float) -> float:
    """Numerically stable log(1 + exp(z))."""
    if z > 30.0:
        return z
    if z < -30.0:
        return math.exp(z)
    return math.log1p(math.exp(z))


def huber_loss_and_grad(mu_hat: float, target_u: float, delta: float) -> tuple[float, float]:
    """Compute Huber loss and exact derivative dL/d(mu_hat) at residual (mu_hat - target_u)."""
    err = mu_hat - target_u
    abs_err = abs(err)
    if abs_err <= delta:
        return 0.5 * err * err, err
    sign = 1.0 if err > 0.0 else -1.0
    return delta * (abs_err - 0.5 * delta), delta * sign


def weighted_bce_loss_and_grad(
    logit_h: float,
    target_h: int,
    w_pos: float,
    w_neg: float,
) -> tuple[float, float]:
    """Compute class-weighted BCE loss and exact derivative dL/d(logit_h)."""
    p_hat = stable_sigmoid(logit_h)
    if target_h == 1:
        loss = w_pos * stable_softplus(-logit_h)
        grad = w_pos * (p_hat - 1.0)
    else:
        loss = w_neg * stable_softplus(logit_h)
        grad = w_neg * p_hat
    return loss, grad


def _local_cosine(text_a: str, text_b: str) -> float:
    vec_a = _l2_normalize(_term_frequencies(tokenize(text_a, drop_stopwords=True, include_bigrams=True)))
    vec_b = _l2_normalize(_term_frequencies(tokenize(text_b, drop_stopwords=True, include_bigrams=True)))
    return sparse_cosine(vec_a, vec_b)


class PairFeaturizer:
    """Deterministic featurizer mapping observable (query_text, card) pairs into R^22."""

    @property
    def input_dim(self) -> int:
        return len(FEATURE_NAMES)

    def featurize(
        self,
        query_text: str,
        candidate: RetrievedCard | ProceduralCard,
        bank: ProceduralCardBank | None = None,
    ) -> tuple[float, ...]:
        """Extract 22 normalized structural, lexical, precondition, and pitfall-hazard features."""
        if isinstance(candidate, RetrievedCard):
            card = candidate.card
            lexical_score = float(candidate.lexical_score)
            field_sims = candidate.field_similarities
            rank_reciprocal = 1.0 / float(max(1, candidate.rank))
        else:
            card = candidate
            rank_reciprocal = 1.0
            if bank is not None and len(bank) > 0:
                q_vec = bank.vectorize_query(query_text)
                idf = bank.idf_weights
                default_idf = math.log(1.0 + len(bank)) + 1.0
                f_sims: dict[str, float] = {}
                combined_tf: dict[str, float] = {}
                for f_name in FIELD_NAMES:
                    f_toks = tokenize(getattr(card, f_name), drop_stopwords=True, include_bigrams=True)
                    f_tf = _term_frequencies(f_toks)
                    f_vec = _l2_normalize({t: v * idf.get(t, default_idf) for t, v in f_tf.items()})
                    f_sims[f_name] = sparse_cosine(q_vec, f_vec)
                    for t, v in f_tf.items():
                        combined_tf[t] = combined_tf.get(t, 0.0) + v
                c_vec = _l2_normalize({t: v * idf.get(t, default_idf) for t, v in combined_tf.items()})
                lexical_score = sparse_cosine(q_vec, c_vec)
                field_sims = f_sims
            else:
                all_card_text = " ".join(getattr(card, f) for f in FIELD_NAMES)
                lexical_score = _local_cosine(query_text, all_card_text)
                field_sims = {f: _local_cosine(query_text, getattr(card, f)) for f in FIELD_NAMES}

        alignment = analyze_constraint_alignment(query_text, card)
        q_tokens = tokenize(query_text, drop_stopwords=True, include_bigrams=False)

        sim_trigger = float(field_sims.get("trigger_pattern", 0.0))
        sim_strategy = float(field_sims.get("strategy_summary", 0.0))
        sim_pre = float(field_sims.get("preconditions", 0.0))
        sim_pit = float(field_sims.get("pitfalls", 0.0))
        sim_ver = float(field_sims.get("verification_step", 0.0))

        conflict_flag = min(1.0, 0.5 * float(alignment.qualifier_conflicts))
        negation_flag = min(1.0, 0.5 * float(alignment.negated_preconditions))
        any_hard_conflict = 1.0 if (alignment.qualifier_conflicts > 0 or alignment.negated_preconditions > 0) else 0.0

        safety_margin = alignment.precondition_recall - alignment.pitfall_hazard
        deceptive_lure_product = lexical_score * alignment.pitfall_hazard
        conflict_lure_product = lexical_score * any_hard_conflict
        validated_match_product = (
            alignment.trigger_overlap
            * alignment.precondition_recall
            * (1.0 - alignment.pitfall_hazard)
            * (1.0 - any_hard_conflict)
        )
        ambiguity_exposure = (
            alignment.trigger_overlap
            * (1.0 - alignment.precondition_recall)
            * (1.0 - alignment.pitfall_hazard)
        )
        topical_vs_pre_gap = lexical_score - alignment.precondition_recall
        query_specificity = min(1.0, len(q_tokens) / 24.0)

        return (
            lexical_score,
            sim_trigger,
            sim_strategy,
            sim_pre,
            sim_pit,
            sim_ver,
            alignment.trigger_overlap,
            alignment.strategy_overlap,
            alignment.precondition_recall,
            alignment.pitfall_hazard,
            alignment.verification_overlap,
            conflict_flag,
            negation_flag,
            any_hard_conflict,
            safety_margin,
            deceptive_lure_product,
            conflict_lure_product,
            validated_match_product,
            ambiguity_exposure,
            topical_vs_pre_gap,
            query_specificity,
            rank_reciprocal,
        )

    def build_training_examples(
        self,
        labels: Sequence[MatchedCounterfactualLabel],
        bank: ProceduralCardBank,
        top_k: int = 5,
    ) -> list[TrainingExample]:
        """Convert counterfactual labels into deterministic TrainingExample records."""
        examples: list[TrainingExample] = []
        retrieval_cache: dict[str, dict[str, RetrievedCard]] = {}
        for item in labels:
            qid = item.query.query_id
            if qid not in retrieval_cache:
                retrieved = bank.retrieve(item.query.text, top_k=max(top_k, len(bank)))
                retrieval_cache[qid] = {rc.card.card_id: rc for rc in retrieved}
            candidate = retrieval_cache[qid].get(item.card.card_id)
            feats = self.featurize(
                item.query.text,
                candidate if candidate is not None else item.card,
                bank=bank,
            )
            examples.append(
                TrainingExample(
                    features=feats,
                    delta_u_bar=item.delta_u_bar,
                    harm_h=item.harm_h,
                    query_id=qid,
                    card_id=item.card.card_id,
                )
            )
        return examples


class TwoHeadSelector:
    """Two-head pure-Python MLP/linear estimator for utility gain mu_hat and harm probability p_hat."""

    def __init__(
        self,
        input_dim: int = len(FEATURE_NAMES),
        hidden_dim: int = 16,
        huber_delta: float = 0.25,
        lambda_harm: float = 1.0,
        l2_reg: float = 1e-3,
        seed: int = 7,
    ) -> None:
        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if hidden_dim < 0:
            raise ValueError("hidden_dim must be >= 0 (0 selects linear two-head architecture).")
        if huber_delta <= 0.0:
            raise ValueError("huber_delta must be strictly positive.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.huber_delta = huber_delta
        self.lambda_harm = lambda_harm
        self.l2_reg = l2_reg

        rng = random.Random(seed)
        if hidden_dim > 0:
            scale_1 = math.sqrt(2.0 / float(input_dim + hidden_dim))
            self.W1: list[list[float]] = [
                [rng.uniform(-scale_1, scale_1) for _ in range(input_dim)]
                for _ in range(hidden_dim)
            ]
            self.b1: list[float] = [0.0 for _ in range(hidden_dim)]
            scale_2 = math.sqrt(1.0 / float(hidden_dim))
            self.w_mu: list[float] = [rng.uniform(-scale_2, scale_2) for _ in range(hidden_dim)]
            self.w_h: list[float] = [rng.uniform(-scale_2, scale_2) for _ in range(hidden_dim)]
        else:
            self.W1 = []
            self.b1 = []
            self.w_mu = []
            self.w_h = []

        lin_scale = math.sqrt(1.0 / float(input_dim)) * 0.25
        self.v_mu: list[float] = [rng.uniform(-lin_scale, lin_scale) for _ in range(input_dim)]
        self.b_mu: float = 0.0
        self.v_h: list[float] = [rng.uniform(-lin_scale, lin_scale) for _ in range(input_dim)]
        self.b_h: float = 0.0

    def _forward_with_hidden(self, features: Sequence[float]) -> tuple[list[float], float, float, float]:
        if len(features) != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features, got {len(features)}.")

        hidden: list[float] = []
        for j in range(self.hidden_dim):
            row = self.W1[j]
            act = self.b1[j]
            for i in range(self.input_dim):
                act += row[i] * features[i]
            hidden.append(math.tanh(act))

        mu_hat = self.b_mu
        logit_h = self.b_h
        for i in range(self.input_dim):
            xi = features[i]
            mu_hat += self.v_mu[i] * xi
            logit_h += self.v_h[i] * xi

        for j in range(self.hidden_dim):
            hj = hidden[j]
            mu_hat += self.w_mu[j] * hj
            logit_h += self.w_h[j] * hj

        p_hat = stable_sigmoid(logit_h)
        return hidden, mu_hat, logit_h, p_hat

    def predict_features(self, features: Sequence[float]) -> SelectorPrediction:
        """Predict (mu_hat, p_hat, harm_logit) from a pre-extracted feature tuple."""
        _, mu_hat, logit_h, p_hat = self._forward_with_hidden(features)
        return SelectorPrediction(mu_hat=mu_hat, p_hat=p_hat, harm_logit=logit_h)

    def predict(
        self,
        query_text: str,
        candidate: RetrievedCard | ProceduralCard,
        featurizer: PairFeaturizer,
        bank: ProceduralCardBank | None = None,
    ) -> SelectorPrediction:
        """Featurize and predict expected utility gain mu_hat and harm probability p_hat."""
        feats = featurizer.featurize(query_text, candidate, bank=bank)
        return self.predict_features(feats)

    def compute_class_weights(
        self,
        examples: Sequence[TrainingExample],
        pos_weight_override: float | None = None,
    ) -> tuple[float, float]:
        """Compute balanced class weights (w_pos, w_neg) for directional harm H_{xm}."""
        if pos_weight_override is not None:
            if pos_weight_override <= 0.0:
                raise ValueError("pos_weight_override must be positive.")
            return float(pos_weight_override), 1.0

        n_total = len(examples)
        if n_total == 0:
            return 1.0, 1.0
        n_pos = sum(ex.harm_h for ex in examples)
        n_neg = n_total - n_pos
        if n_pos == 0 or n_neg == 0:
            return 1.0, 1.0
        w_pos = n_total / (2.0 * float(n_pos))
        w_neg = n_total / (2.0 * float(n_neg))
        return w_pos, w_neg

    def compute_loss_and_gradients(
        self,
        examples: Sequence[TrainingExample],
        w_pos: float = 1.0,
        w_neg: float = 1.0,
    ) -> tuple[float, SelectorGradients]:
        """Compute exact empirical Huber + weighted-BCE + L2 loss and analytical parameter gradients."""
        if not examples:
            raise ValueError("Cannot compute loss on empty example sequence.")

        d_in = self.input_dim
        d_hid = self.hidden_dim
        inv_n = 1.0 / float(len(examples))

        dW1 = [[0.0 for _ in range(d_in)] for _ in range(d_hid)]
        db1 = [0.0 for _ in range(d_hid)]
        dw_mu = [0.0 for _ in range(d_hid)]
        dv_mu = [0.0 for _ in range(d_in)]
        db_mu = 0.0
        dw_h = [0.0 for _ in range(d_hid)]
        dv_h = [0.0 for _ in range(d_in)]
        db_h = 0.0

        data_loss = 0.0
        for ex in examples:
            x = ex.features
            hidden, mu_hat, logit_h, _ = self._forward_with_hidden(x)

            l_u, g_u = huber_loss_and_grad(mu_hat, ex.delta_u_bar, self.huber_delta)
            l_h, raw_g_h = weighted_bce_loss_and_grad(logit_h, ex.harm_h, w_pos=w_pos, w_neg=w_neg)
            data_loss += l_u + self.lambda_harm * l_h

            g_mu = g_u * inv_n
            g_h = (self.lambda_harm * raw_g_h) * inv_n

            db_mu += g_mu
            db_h += g_h

            for i in range(d_in):
                xi = x[i]
                dv_mu[i] += g_mu * xi
                dv_h[i] += g_h * xi

            for j in range(d_hid):
                hj = hidden[j]
                dw_mu[j] += g_mu * hj
                dw_h[j] += g_h * hj

                dh_j = g_mu * self.w_mu[j] + g_h * self.w_h[j]
                dh_pre_j = dh_j * (1.0 - hj * hj)
                db1[j] += dh_pre_j
                row_grad = dW1[j]
                for i in range(d_in):
                    row_grad[i] += dh_pre_j * x[i]

        reg = self.l2_reg
        l2_sq = 0.0
        for i in range(d_in):
            l2_sq += self.v_mu[i] * self.v_mu[i] + self.v_h[i] * self.v_h[i]
            dv_mu[i] += reg * self.v_mu[i]
            dv_h[i] += reg * self.v_h[i]

        for j in range(d_hid):
            l2_sq += self.w_mu[j] * self.w_mu[j] + self.w_h[j] * self.w_h[j]
            dw_mu[j] += reg * self.w_mu[j]
            dw_h[j] += reg * self.w_h[j]
            row_w = self.W1[j]
            row_g = dW1[j]
            for i in range(d_in):
                w_val = row_w[i]
                l2_sq += w_val * w_val
                row_g[i] += reg * w_val

        total_loss = data_loss * inv_n + 0.5 * reg * l2_sq
        grads = SelectorGradients(
            dW1=dW1,
            db1=db1,
            dw_mu=dw_mu,
            dv_mu=dv_mu,
            db_mu=db_mu,
            dw_h=dw_h,
            dv_h=dv_h,
            db_h=db_h,
        )
        return total_loss, grads

    def fit(
        self,
        examples: Sequence[TrainingExample],
        epochs: int = 220,
        learning_rate: float = 0.08,
        momentum: float = 0.85,
        pos_weight_override: float | None = None,
    ) -> FitSummary:
        """Train both heads jointly via analytical gradient descent with Nesterov/heavy-ball momentum."""
        if not examples:
            raise ValueError("Training requires at least one TrainingExample.")
        if epochs <= 0 or learning_rate <= 0.0:
            raise ValueError("epochs and learning_rate must be positive.")

        w_pos, w_neg = self.compute_class_weights(examples, pos_weight_override=pos_weight_override)

        d_in = self.input_dim
        d_hid = self.hidden_dim
        vel_W1 = [[0.0 for _ in range(d_in)] for _ in range(d_hid)]
        vel_b1 = [0.0 for _ in range(d_hid)]
        vel_w_mu = [0.0 for _ in range(d_hid)]
        vel_v_mu = [0.0 for _ in range(d_in)]
        vel_b_mu = 0.0
        vel_w_h = [0.0 for _ in range(d_hid)]
        vel_v_h = [0.0 for _ in range(d_in)]
        vel_b_h = 0.0

        initial_loss = 0.0
        final_loss = 0.0

        for epoch in range(epochs):
            loss, grads = self.compute_loss_and_gradients(examples, w_pos=w_pos, w_neg=w_neg)
            if epoch == 0:
                initial_loss = loss
            final_loss = loss

            lr = learning_rate / (1.0 + 0.004 * epoch)

            vel_b_mu = momentum * vel_b_mu - lr * grads.db_mu
            self.b_mu += vel_b_mu

            vel_b_h = momentum * vel_b_h - lr * grads.db_h
            self.b_h += vel_b_h

            for i in range(d_in):
                vel_v_mu[i] = momentum * vel_v_mu[i] - lr * grads.dv_mu[i]
                self.v_mu[i] += vel_v_mu[i]

                vel_v_h[i] = momentum * vel_v_h[i] - lr * grads.dv_h[i]
                self.v_h[i] += vel_v_h[i]

            for j in range(d_hid):
                vel_b1[j] = momentum * vel_b1[j] - lr * grads.db1[j]
                self.b1[j] += vel_b1[j]

                vel_w_mu[j] = momentum * vel_w_mu[j] - lr * grads.dw_mu[j]
                self.w_mu[j] += vel_w_mu[j]

                vel_w_h[j] = momentum * vel_w_h[j] - lr * grads.dw_h[j]
                self.w_h[j] += vel_w_h[j]

                v_row = vel_W1[j]
                w_row = self.W1[j]
                g_row = grads.dW1[j]
                for i in range(d_in):
                    v_row[i] = momentum * v_row[i] - lr * g_row[i]
                    w_row[i] += v_row[i]

        final_loss, _ = self.compute_loss_and_gradients(examples, w_pos=w_pos, w_neg=w_neg)
        return FitSummary(
            epochs=epochs,
            initial_loss=initial_loss,
            final_loss=final_loss,
            w_pos=w_pos,
            w_neg=w_neg,
        )
