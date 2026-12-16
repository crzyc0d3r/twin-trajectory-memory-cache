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
2. Estimate the causal effect of each candidate card via **matched counterfactual twin rollouts** sharing Common Random Numbers under an explicit call and token budget $`(B_{\text{call}}, B_{\text{tok}})`$.
3. Train a **pure-Python two-head selector** predicting both expected utility gain $`\hat{\mu}_{xm}`$ and directional harm probability $`\hat{p}_{xm}`$.
4. Calibrate finite-sample **split-conformal uncertainty margins** $`(q_U, q_H)`$ to admit **at most one** card from top-$`k`$ candidates when conservative lower-bound utility is positive and conservative upper-bound harm risk is bounded—otherwise safely abstaining (`None`).

---

## Mathematical Formulation

### 1. Matched Twin Rollouts & Trajectory Utility

For a query $`x`$ and seed $`s`$, compare a rollout with card $`m`$ to a rollout without memory ($`m=0`$). Both runs use the same random draws and the same call and token budgets $`(B_{\mathrm{call}}, B_{\mathrm{tok}})`$.

Verified task completion $`Y(T) \in \{0, 1\}`$ and rubric progress $`R(T) \in [0, 1]`$ increase utility. Normalized budget consumption $`C(T) \in [0, 1]`$ reduces it.

```math
\begin{aligned}
C(T) &= \frac{1}{2}\min\!\left(1, \frac{\mathrm{calls}}{B_{\mathrm{call}}}\right)
       + \frac{1}{2}\min\!\left(1, \frac{\mathrm{tokens}}{B_{\mathrm{tok}}}\right), \\[4pt]
U(T) &= Y(T) + 0.10\,R(T) - 0.05\,C(T).
\end{aligned}
```

Let $`S`$ be the set of matched seeds. For each seed, $`Y_m^{(s)}`$ and $`Y_0^{(s)}`$ are the completion indicators with and without the card. A seed counts as harmful if the card loses a completion or reduces utility by more than $`\delta_{\mathrm{harm}}`$.

```math
\begin{aligned}
\Delta U^{(s)} &= U(T(x, m, s)) - U(T(x, 0, s)), \\[4pt]
h_s &= \mathbb{I}\!\left[
  Y_0^{(s)} > Y_m^{(s)} \lor \Delta U^{(s)} < -\delta_{\mathrm{harm}}
\right], \\[4pt]
\bar{\Delta}_U(x,m) &= \frac{1}{|S|}\sum_{s \in S} \Delta U^{(s)}.
\end{aligned}
```

The pair receives a harm label if the mean completion rate falls, the mean utility loss exceeds the margin, or at least half the seeds are harmful. Bars denote averages over $`S`$.

```math
H_{xm} = \mathbb{I}\left[
\begin{aligned}
& \bar{Y}(x,0) > \bar{Y}(x,m) \\[4pt]
& \lor \bar{\Delta}_U(x,m) < -\delta_{\mathrm{harm}} \\[4pt]
& \lor \frac{1}{|S|}\sum_{s \in S} h_s \ge \frac{1}{2}
\end{aligned}
\right].
```

### 2. Two-Head Utility & Directional-Harm Selector

The selector uses 22 features $`\phi(x, m)`$, including per-field TF-IDF cosine similarities, precondition token recall, pitfall overlap, opposing qualifiers, and ambiguity. The skip-connected MLP (linear when `hidden_dim=0`) predicts utility gain $`\hat{\mu}_i`$ and harm probability $`\hat{p}_i = \sigma(\hat{z}_i)`$ for each training pair $`i`$.

Training combines Huber loss with class-weighted binary cross-entropy. The regularization term applies to weights $`\theta_w`$ only.

```math
\begin{aligned}
L_{U,i} &= \ell_{\mathrm{Huber}}(\hat{\mu}_i - \bar{\Delta}_{U,i}; \delta), \\[4pt]
L_{H,i} &= \ell_{\mathrm{wBCE}}(\hat{z}_i, H_i; w_+, w_-), \\[4pt]
\mathcal{L}(\theta) &= \frac{1}{N} \sum_{i=1}^{N}
   (L_{U,i} + \lambda_{\mathrm{harm}} L_{H,i})
   + \frac{\gamma}{2} \|\theta_w\|_2^2.
\end{aligned}
```

Huber loss limits the influence of large errors. A slightly positive utility prediction $`\hat{\mu}_{xm}`$ can therefore mask severe regressions on ambiguous queries. The harm head and calibration margins account for this risk.

### 3. Split-Conformal Risk Calibration & Selective Admission Gate

For $`n`$ held-out exchangeable calibration pairs and miscoverage rate $`\alpha \in (0, 1)`$, compute separate one-sided residuals and the finite-sample rank $`r`$.

```math
\begin{aligned}
s_{U,i} &= \max(0, \hat{\mu}_i - \bar{\Delta}_{U,i}), \\[4pt]
s_{H,i} &= \max(0, H_i - \hat{p}_i), \\[4pt]
r &= \lceil (n+1)(1-\alpha) \rceil.
\end{aligned}
```

Sort each residual list in ascending order. The margins $`q_U`$ and $`q_H`$ are the respective values at rank $`r`$, counting from one. If $`r = n+1`$, use $`+\infty`$ for the margin.

At test time, retrieve the top-$`k`$ candidates $`\mathcal{C}_k(x)`$ from the **frozen** `ProceduralCardBank`. A card must pass both thresholds.

```math
\mathcal{E}(x) = \left\{
 m \in \mathcal{C}_k(x) \mid
 \begin{aligned}
 \hat{\mu}_{xm} - q_U &> \tau_u, \\[4pt]
 \hat{p}_{xm} + q_H &\le \tau_h
 \end{aligned}
\right\}.
```

Admit a single card with the highest conservative utility, or abstain if none qualify.

```math
m^*(x) =
\begin{cases}
\arg\max_{m \in \mathcal{E}(x)} (\hat{\mu}_{xm} - q_U)
    & \text{if } \mathcal{E}(x) \neq \emptyset, \\[4pt]
\mathrm{None} & \text{otherwise}.
\end{cases}
```

---

## Architecture Workflow

![Matched rollouts estimate benefit and harm. Calibrated bounds admit at most one memory card.](docs/architecture.svg)

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `twin_memory_cache/__init__.py` | Public package API exporting cards, counterfactual rollout types, two-head selector, conformal calibrator, and LLM adapter. |
| `twin_memory_cache/cards.py` | Immutable five-field `ProceduralCard` (`trigger_pattern`, `strategy_summary`, `preconditions`, `pitfalls`, `verification_step`), injection/secret sanitizer, TF-IDF cosine deduplicator, `FrozenBankError` guard, and top-$`k`$ lexical retriever. |
| `twin_memory_cache/counterfactual.py` | Common-Random-Numbers paired rollout simulator enforcing $`(B_{\text{call}}, B_{\text{tok}})`$, computing $`Y(T)`$, $`R(T)`$, $`C(T)`$, $`U(T)`$, $`\bar{\Delta}_U`$, and $`H_{xm}`$, plus multi-domain reference cards and workload generator. |
| `twin_memory_cache/selector.py` | Deterministic 22-feature `PairFeaturizer` and pure-Python `TwoHeadSelector` (MLP or linear) trained with exact analytical Huber + class-weighted BCE gradients. |
| `twin_memory_cache/calibration.py` | Finite-sample `conformal_quantile`, `SplitConformalCalibrator` ($`q_U, q_H`$ and empirical coverage verification), and `RiskGatedMemoryGate` enforcing frozen-bank at-most-one admission. |
| `twin_memory_cache/llm_adapter.py` | Optional stdlib `urllib.request` adapter (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) for five-field card distillation and live rollout scoring, falling back deterministically when unset. |
| `twin_memory_cache/cli.py` | End-to-end benchmark runner comparing `no-memory`, `always-top-1`, `uncalibrated-utility`, and `conformal-risk-gated` policies in ASCII table or JSON mode. |
| `twin_memory_cache/__main__.py` | Module execution entry point enabling `python -m twin_memory_cache`. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_twin_cache.py` | Comprehensive stdlib `unittest` suite verifying conformal coverage, deceptive-card abstention, at-most-one frozen-bank invariant, finite-difference analytical gradients, sanitizer/deduplicator, adapter mocks, and CLI policy benchmarks. |

---

## Run & Test Instructions

Requires Python 3.10+ and the standard library only.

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
