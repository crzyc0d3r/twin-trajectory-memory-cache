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

## Practical Use Cases

Three standalone offline workflows under `use_cases/` demonstrate how to apply the five-field card bank, matched counterfactual rollout labeling, two-head selector, and split-conformal risk gate to distinct operational domains:

1. **SRE Incident Runbook Admission & Deceptive-Playbook Guard (`use_cases/incident_runbook_admission.py`)**
   - Distills 13 noisy incident post-mortem logs (including leaked tokens, prompt injections, and near-duplicates) via `TrajectoryLLMAdapter.distill_trajectory_to_card`, `sanitize_card`, and `deduplicate_cards` into a frozen 10-card `ProceduralCardBank`.
   - Evaluates matched counterfactual rollouts (`CounterfactualSimulator`), trains `TwoHeadSelector`, calibrates `SplitConformalCalibrator`, and gates live triage with `RiskGatedMemoryGate`.
   - Cuts directional harm from `50.0%` (`always-top-1`) and `8.2%` (`uncalibrated-utility`) down to `0.0%`, raises incident resolution accuracy from `60.5%` (`no-memory`) to `90.7%`, blocks 55 deceptive rank-1 traps, and rescues 9 incidents by safely reranking to a valid rank-2 sibling runbook.

2. **SLA Risk-Budget Operating Point Selection (`use_cases/policy_risk_frontier.py`)**
   - Sweeps 5 risk-gate profiles (`ultra_strict`, `strict_sla`, `harm_guarded`, `aggressive`, `unrestricted`) across an 8-card enterprise data-pipeline bank on an 80-query validation split using `SplitConformalCalibrator` and `RiskGatedMemoryGate` against a strict `2.0%` directional-harm SLA (`max_harm_rate=0.02`), then scores the selected operating point and order-invariant baselines on a separate untouched 100-query held-out split.
   - Rejects aggressive profiles that breach the SLA (`5.0%` and `37.5%` validation harm) and selects `strict_sla` (`0.0%` held-out harm vs `44.0%` `always-top-1` and `8.0%` `uncalibrated-utility`, `+0.281` mean utility gain, `82.2%` accuracy vs `56.0%` without memory).
   - Isolates the directional-harm gate via a controlled ablation at fixed `alpha=0.35, tau_u=-0.65` (`93` candidates blocked solely by the harm ceiling, cutting held-out harm from `25.0%` to `0.0%`), verifies finite-sample monotone conformal margins across miscoverage levels, and confirms safe zero-admission abstention when `conformal_quantile` returns an infinite margin on tiny calibration splits.

3. **Drift-Aware Conformal Recalibration Under Workload Shift (`use_cases/distribution_shift_guard.py`)**
   - Trains and calibrates a frozen 8-card CI/CD automation gate on nominal traffic, then evaluates it under a surge of under-specified shifted traffic where stale pre-shift margins suffer `27.8%` canary coverage deficit and `21.7%` directional harm.
   - Conditionally recalibrates only the split-conformal margins when the canary coverage deficit exceeds `drift_tolerance` (preserving stale margins unchanged on stationary traffic or when within tolerance), keeping the frozen `ProceduralCardBank` fingerprint and selector weights untouched while restoring held-out utility coverage from `63.3%` to `85.8%`, eliminating stale harm (`21.7% -> 0.0%`), and lifting accuracy from `73.3%` to `87.0%`.

Run all practical use cases (offline, zero API keys required):

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --only incident_runbook_admission --seed 42
```

---

## Benchmarks

`benchmarks/bench_use_cases.py` measures wall-clock latency via `time.perf_counter()` across repeated iterations and peak Python memory via an isolated `tracemalloc` pass (separate from timing so instrumentation does not skew latency), pairing each solution workload with a fair baseline and a multi-scale profile.

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --runs 5 --seed 42 --json
```

Measured locally on Python 3.13 (standard library only, `--runs 5 --warmup 1 --seed 42`; latency and memory vary by hardware while quality metrics are deterministic):

| Use Case | Timed Workload | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak (KB) | Baseline (ms) | Quality Highlight |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `incident_runbook_admission` | Risk-gated admission (`110` incidents, `top_k=5`) vs naive top-1 TF-IDF | 40.65 | 40.71 | 40.97 | 24.60 | 25.60 | 6.13 | `0.0%` harm vs `50.0%` top-1; `90.7%` acc; `8.2%` sibling rerank |
| `policy_risk_frontier` | 5-profile conformal calibration + validation sweep (`80` queries) vs uncalibrated sweep | 125.18 | 125.17 | 125.54 | 7.99 | 23.13 | 117.44 | `strict_sla` selected (`0.0%` held-out harm, `+0.281` delta U); harm gate cuts `25.0% -> 0.0%` |
| `distribution_shift_guard` | Canary drift audit (`180`) + recalibration + serving (`120` queries) vs stale gate | 36.36 | 36.40 | 36.63 | 27.51 | 22.82 | 33.26 | `3.22 ms` canary recalibration; harm `21.7% -> 0.0%`; acc `73.3% -> 87.0%` |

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
| `tests/test_use_cases.py` | Offline regression and edge-case tests for all three practical use cases, defensive isolation, `PYTHONHASHSEED` determinism, and benchmark harness CLI/schema invariants. |
| `use_cases/__init__.py` | Practical use-case package exports and unified `run_all_use_cases` runner. |
| `use_cases/__main__.py` | CLI entry point enabling `python -m use_cases` (`--json`, `--seed`, `--only`). |
| `use_cases/_common.py` | Shared input validation, counterfactual batch collection, and policy evaluation helpers. |
| `use_cases/incident_runbook_admission.py` | Use Case 1: SRE post-mortem distillation, sanitization/deduplication, deceptive-trap blocking, and safe sibling runbook reranking. |
| `use_cases/policy_risk_frontier.py` | Use Case 2: Enterprise data-pipeline conformal Pareto frontier, SLA operating-point selection, monotone margins, and small-sample safe abstention. |
| `use_cases/distribution_shift_guard.py` | Use Case 3: Cloud/CI workload drift detection and frozen-bank canary split-conformal recalibration. |
| `benchmarks/__init__.py` | Offline benchmark package exports. |
| `benchmarks/bench_use_cases.py` | Reproducible latency, peak-memory, baseline-comparison, and multi-scale benchmark suite (`python -m benchmarks.bench_use_cases`). |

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
