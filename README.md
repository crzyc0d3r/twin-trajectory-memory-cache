# Twin-Trajectory Memory Cache

**Risk-Gated Selective Procedural Memory Admission via Matched Counterfactuals**

Two-head utility and directional-harm procedural memory gate calibrated with conformal quantiles from matched with/without trajectory pairs.

- **Paper**: [https://arxiv.org/abs/2612.24730](https://arxiv.org/abs/2612.24730)
- **HTML Version**: [https://arxiv.org/html/2612.24730v1](https://arxiv.org/html/2612.24730v1)

---

## Problem Statement

Retrieving a topically similar procedural memory card often misleads search or tool-use agents on edge cases, causing regressions worse than running without memory. High lexical or semantic similarity frequently reflects shared domain vocabulary—and can even be amplified when an incoming task triggers terms mentioned inside a card's failure caveats—while essential operational preconditions (such as API schema version, read/write instance role, idempotency guarantees, or online registry access) are violated or unverified.

Relevance alone cannot predict whether injecting a procedural memory card helps or harms. **Twin-Trajectory Memory Cache** treats memory injection as a risk-controlled intervention:

1. Structure reusable procedures into **immutable five-field cards** separating trigger cues from preconditions, pitfalls, and verification checks.
2. Estimate the causal effect of each candidate card via **matched counterfactual twin rollouts** sharing Common Random Numbers under an explicit call and token budget $(B_{\text{call}}, B_{\text{tok}})$.
3. Train a **pure-Python two-head selector** predicting both expected utility gain $\hat{\mu}_{xm}$ and directional harm probability $\hat{p}_{xm}$.
4. Calibrate finite-sample **split-conformal uncertainty margins** $(q_U, q_H)$ to admit **at most one** card from top-$k$ candidates when conservative lower-bound utility is positive and conservative upper-bound harm risk is bounded—otherwise safely abstaining (`None`).

---

## Mathematical Formulation

### 1. Matched Twin Rollouts & Trajectory Utility

For query $x$, candidate procedural card $m$ (or $0$ denoting no-memory execution), seed $s$, and rollout budget $(B_{\text{call}}, B_{\text{tok}})$, paired trajectories $T(x, m, s)$ and $T(x, 0, s)$ are evaluated against matched exogenous draws:

$$U(T) = Y(T) + 0.10 \cdot R(T) - 0.05 \cdot C(T)$$

where:
- $Y(T) \in \{0, 1\}$ is verified final task completion,
- $R(T) \in [0, 1]$ is intermediate subgoal/rubric progress,
- $C(T) = \frac{1}{2}\min\!\left(1, \frac{\text{calls}}{B_{\text{call}}}\right) + \frac{1}{2}\min\!\left(1, \frac{\text{tokens}}{B_{\text{tok}}}\right) \in [0, 1]$ is normalized budget consumption.

Across matched seed set $S$, the counterfactual expected utility gain $\bar{\Delta}_U(x, m)$ and binary directional harm indicator $H_{xm} \in \{0, 1\}$ are:

$$\bar{\Delta}_U(x, m) = \frac{1}{|S|} \sum_{s \in S} \Big( U(T(x, m, s)) - U(T(x, 0, s)) \Big)$$

$$H_{xm} = \mathbb{I}\!\left[ \bar{Y}(x, 0) > \bar{Y}(x, m) \;\lor\; \bar{\Delta}_U(x, m) < -\delta_{\text{harm}} \;\lor\; \frac{1}{|S|}\sum_{s \in S} \mathbb{I}\!\left[Y_0^{(s)} > Y_m^{(s)} \lor \Delta U^{(s)} < -\delta_{\text{harm}}\right] \ge 0.5 \right]$$

### 2. Two-Head Utility & Directional-Harm Selector

Over deterministic 22-dimensional structural features $\phi(x, m)$ capturing per-field TF-IDF cosine similarities, precondition token recall, pitfall hazard overlap, opposing operational qualifiers, and ambiguity exposure, a pure-Python skip-connected MLP (or linear model when `hidden_dim=0`) predicts $(\hat{\mu}_{xm}, \hat{p}_{xm})$ via analytical backpropagation on Huber + class-weighted Binary Cross-Entropy loss:

$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \Big( \ell_{\text{Huber}}(\hat{\mu}_i - \bar{\Delta}_{U,i}; \delta) + \lambda_{\text{harm}} \, \ell_{\text{wBCE}}(\hat{z}_i, H_i; w_+, w_-) \Big) + \frac{\gamma}{2} \|\theta_w\|_2^2$$

Because robust Huber loss clips heavy downside crash residuals on partially specified ambiguous queries, raw point estimates $\hat{\mu}_{xm}$ alone can remain slightly positive even when tail regressions make expected net utility negative—motivating explicit harm modeling and conformal calibration.

### 3. Split-Conformal Risk Calibration & Selective Admission Gate

On $n$ held-out exchangeable calibration pairs at target miscoverage rate $\alpha \in (0, 1)$, compute one-sided nonconformity quantiles at finite-sample level $\frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}$:

$$q_U = Q_{1-\alpha}\!\Big(\max(0, \hat{\mu}_i - \bar{\Delta}_{U,i})\Big), \qquad q_H = Q_{1-\alpha}\!\Big(\max(0, H_i - \hat{p}_i)\Big)$$

At test time, retrieve top-$k$ candidates $\mathcal{C}_k(x)$ from the **frozen** `ProceduralCardBank` and filter to the dual-threshold safe set:

$$\mathcal{E}(x) = \Big\{ m \in \mathcal{C}_k(x) \;\Big|\; \hat{\mu}_{xm} - q_U > \tau_u \;\land\; \hat{p}_{xm} + q_H \le \tau_h \Big\}$$

Admit at most one card maximizing conservative utility:

$$m^*(x) = \begin{cases} \arg\max_{m \in \mathcal{E}(x)} (\hat{\mu}_{xm} - q_U) & \text{if } \mathcal{E}(x) \neq \emptyset, \\ \text{None (abstain)} & \text{otherwise.} \end{cases}$$

---

## Architecture Workflow

```mermaid
flowchart TD
    A["Raw Trajectories / Domain Procedures"] --> B["Sanitizer & Near-Duplicate Deduplicator"]
    B --> C["Frozen Five-Field ProceduralCardBank"]
    C --> D["Top-k TF-IDF + Cosine Candidate Retrieval"]
    D --> E["Matched Twin Rollouts: T(x, m, s) vs T(x, 0, s)"]
    E --> F["Counterfactual Labels: Delta_U_bar and Harm H_xm"]
    F --> G["Two-Head Selector Training: Huber + Weighted BCE"]
    G --> H["Split-Conformal Calibration: q_U and q_H"]
    H --> I{"Risk-Gated Test-Time Admission"}
    I -->|"mu_hat - q_U > tau_u AND p_hat + q_H <= tau_h"| J["Admit Single Best Card Maximizing mu_hat - q_U"]
    I -->|"No Candidate Passes Dual Gate"| K["Abstain (None): Run Base Agent Safely"]
```

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `twin_memory_cache/__init__.py` | Public package API exporting cards, counterfactual rollout types, two-head selector, conformal calibrator, and LLM adapter. |
| `twin_memory_cache/cards.py` | Immutable five-field `ProceduralCard` (`trigger_pattern`, `strategy_summary`, `preconditions`, `pitfalls`, `verification_step`), injection/secret sanitizer, TF-IDF cosine deduplicator, `FrozenBankError` guard, and top-$k$ lexical retriever. |
| `twin_memory_cache/counterfactual.py` | Common-Random-Numbers paired rollout simulator enforcing $(B_{\text{call}}, B_{\text{tok}})$, computing $Y(T)$, $R(T)$, $C(T)$, $U(T)$, $\bar{\Delta}_U$, and $H_{xm}$, plus multi-domain reference cards and workload generator. |
| `twin_memory_cache/selector.py` | Deterministic 22-feature `PairFeaturizer` and pure-Python `TwoHeadSelector` (MLP or linear) trained with exact analytical Huber + class-weighted BCE gradients. |
| `twin_memory_cache/calibration.py` | Finite-sample `conformal_quantile`, `SplitConformalCalibrator` ($q_U, q_H$ and empirical coverage verification), and `RiskGatedMemoryGate` enforcing frozen-bank at-most-one admission. |
| `twin_memory_cache/llm_adapter.py` | Optional stdlib `urllib.request` adapter (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) for five-field card distillation and live rollout scoring, falling back deterministically when unset. |
| `twin_memory_cache/cli.py` | End-to-end benchmark runner comparing `no-memory`, `always-top-1`, `uncalibrated-utility`, and `conformal-risk-gated` policies in ASCII table or JSON mode. |
| `twin_memory_cache/__main__.py` | Module execution entry point enabling `python -m twin_memory_cache`. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_twin_cache.py` | Comprehensive stdlib `unittest` suite verifying conformal coverage, deceptive-card abstention, at-most-one frozen-bank invariant, finite-difference analytical gradients, sanitizer/deduplicator, adapter mocks, and CLI policy benchmarks. |

---

## Run & Test Instructions

Zero third-party packages are required (Python $\ge 3.10$ standard library only).

### 1. Run the Policy Benchmark CLI

```bash
python -m twin_memory_cache
```

Emit structured JSON metrics or customize calibration/threshold parameters:

```bash
python -m twin_memory_cache --alpha 0.10 --tau-u 0.02 --tau-h 0.35 --top-k 5 --json
```

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Live LLM HTTP Adapter

By default, `TrajectoryLLMAdapter` runs completely offline via the deterministic distiller and `CounterfactualSimulator`. To enable live five-field trajectory distillation and rollout scoring over stdlib `urllib.request`, export either OpenAI or Anthropic credentials:

```bash
# Option A: OpenAI chat completions endpoint
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"

# Option B: Anthropic messages endpoint (both key and model identifier from env)
export ANTHROPIC_API_KEY="your-key"
export ANTHROPIC_MODEL="your-configured-model-id"
```

When neither key is set (or on transient network errors when `fallback_on_error=True`), execution falls back seamlessly to the deterministic engine.
