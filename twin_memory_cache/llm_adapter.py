"""Optional stdlib HTTP LLM adapter for five-field card distillation and live rollout scoring."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping
import urllib.error
import urllib.request

from .cards import FIELD_NAMES, ProceduralCard, sanitize_card
from .counterfactual import (
    CounterfactualSimulator,
    RolloutBudget,
    TaskQuery,
    TrajectoryResult,
    TrajectoryStep,
    compute_trajectory_utility,
)


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output (handling optional markdown fences)."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(raw_text)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON object.")


def _deterministic_distill(
    raw_trajectory: str,
    task_description: str = "",
    card_id: str = "",
) -> ProceduralCard:
    """Deterministically distill a raw execution log into a sanitized five-field ProceduralCard."""
    lines = [ln.strip() for ln in raw_trajectory.splitlines() if ln.strip()]
    if not lines and not task_description.strip():
        raise ValueError("Cannot distill an empty trajectory without task_description.")

    trigger_source = task_description.strip() or lines[0]

    action_lines: list[str] = []
    precondition_lines: list[str] = []
    pitfall_lines: list[str] = []
    verify_lines: list[str] = []

    for line in lines:
        lower = line.lower()
        if any(k in lower for k in ("precondition", "require", "assuming", "must support", "version", "endpoint")):
            precondition_lines.append(line)
        if any(k in lower for k in ("pitfall", "warning", "avoid", "error", "fail", "regression", "timeout")):
            pitfall_lines.append(line)
        if any(k in lower for k in ("verify", "assert", "confirm", "check", "validate")):
            verify_lines.append(line)
        if any(k in lower for k in ("step", "call", "action", "execute", "query", "fetch", "run")):
            action_lines.append(line)

    strategy_text = (
        " ".join(action_lines[:3])
        if action_lines
        else " ".join(lines[: min(3, len(lines))]) or trigger_source
    )
    preconditions_text = (
        " ".join(precondition_lines[:2])
        if precondition_lines
        else f"Environment compatible with: {trigger_source}"
    )
    pitfalls_text = (
        " ".join(pitfall_lines[:2])
        if pitfall_lines
        else "Avoid applying procedure when schema versions, write permissions, or state locks differ."
    )
    verification_text = (
        " ".join(verify_lines[:2])
        if verify_lines
        else "Confirm output invariants, row/item counts, and zero error status codes before returning."
    )

    raw_card = ProceduralCard(
        trigger_pattern=trigger_source,
        strategy_summary=strategy_text,
        preconditions=preconditions_text,
        pitfalls=pitfalls_text,
        verification_step=verification_text,
        card_id=card_id,
    )
    return sanitize_card(raw_card)


class TrajectoryLLMAdapter:
    """Stdlib urllib.request adapter supporting OpenAI and Anthropic endpoints with deterministic fallback."""

    def __init__(
        self,
        *,
        simulator: CounterfactualSimulator | None = None,
        timeout_seconds: float = 25.0,
        fallback_on_error: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.simulator = simulator or CounterfactualSimulator()
        self.timeout_seconds = timeout_seconds
        self.fallback_on_error = fallback_on_error
        self._env = env

    def _get_env(self, key: str, default: str = "") -> str:
        source = self._env if self._env is not None else os.environ
        return str(source.get(key, default)).strip()

    @property
    def active_provider(self) -> str:
        """Return 'openai', 'anthropic', or 'deterministic' based on configured environment variables."""
        if self._get_env("OPENAI_API_KEY"):
            return "openai"
        if self._get_env("ANTHROPIC_API_KEY") and self._get_env("ANTHROPIC_MODEL"):
            return "anthropic"
        return "deterministic"

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._get_env("OPENAI_API_KEY")
        model = self._get_env("OPENAI_MODEL", "gpt-4o-mini")
        url = self._get_env("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")

        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._get_env("ANTHROPIC_API_KEY")
        model = self._get_env("ANTHROPIC_MODEL")
        if not model:
            raise ValueError("ANTHROPIC_MODEL environment variable must be set when ANTHROPIC_API_KEY is used.")
        url = self._get_env("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages")

        payload = {
            "model": model,
            "max_tokens": 800,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        blocks = body.get("content", [])
        if not blocks or not isinstance(blocks, list):
            raise ValueError("Unexpected empty content array from messages endpoint.")
        return str(blocks[0].get("text", ""))

    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        provider = self.active_provider
        if provider == "openai":
            raw = self._call_openai(system_prompt, user_prompt)
        elif provider == "anthropic":
            raw = self._call_anthropic(system_prompt, user_prompt)
        else:
            raise RuntimeError("No live provider configured.")
        return _extract_json_object(raw)

    def distill_trajectory_to_card(
        self,
        raw_trajectory: str,
        task_description: str = "",
        card_id: str = "",
    ) -> ProceduralCard:
        """Distill a raw tool-use trajectory into a sanitized five-field ProceduralCard."""
        if self.active_provider == "deterministic":
            if self._get_env("ANTHROPIC_API_KEY") and not self._get_env("ANTHROPIC_MODEL") and not self.fallback_on_error:
                raise ValueError("ANTHROPIC_MODEL environment variable must be set when ANTHROPIC_API_KEY is used.")
            return _deterministic_distill(raw_trajectory, task_description=task_description, card_id=card_id)

        system_prompt = (
            "You extract structured reusable procedural memory cards from agent trajectories. "
            "Respond ONLY with a single JSON object containing exact string keys: "
            "trigger_pattern, strategy_summary, preconditions, pitfalls, verification_step."
        )
        user_prompt = (
            f"Task Description:\n{task_description}\n\n"
            f"Raw Trajectory:\n{raw_trajectory}\n\n"
            "Return JSON with the five required fields."
        )

        try:
            payload = self._complete_json(system_prompt, user_prompt)
            for name in FIELD_NAMES:
                if name not in payload or not str(payload[name]).strip():
                    raise ValueError(f"Distilled JSON missing required field '{name}'.")
            payload_with_id = {name: str(payload[name]) for name in FIELD_NAMES}
            if card_id:
                payload_with_id["card_id"] = card_id
            return ProceduralCard.from_dict(payload_with_id, sanitize=True)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
            if not self.fallback_on_error:
                raise
            return _deterministic_distill(raw_trajectory, task_description=task_description, card_id=card_id)

    def score_rollout(
        self,
        query: TaskQuery,
        card: ProceduralCard | None,
        seed: int = 0,
        budget: RolloutBudget | None = None,
    ) -> TrajectoryResult:
        """Execute live LLM rollout scoring when configured, falling back to deterministic simulator."""
        active_budget = budget or self.simulator.budget
        if self.active_provider == "deterministic":
            return self.simulator.simulate_rollout(query, card, seed=seed, budget=active_budget)

        card_block = "NONE (solve from scratch without procedural memory)."
        if card is not None:
            card_block = json.dumps(card.to_dict(), indent=2)

        system_prompt = (
            "Evaluate the tool-use task under the specified call and token budget. "
            "Respond ONLY with JSON keys: outcome_y (0 or 1), progress_r (0.0 to 1.0), "
            "calls_used (int), tokens_used (int), step_note (string)."
        )
        user_prompt = (
            f"Task ID: {query.query_id}\n"
            f"Seed: {seed}\n"
            f"Budget: max_calls={active_budget.max_calls}, max_tokens={active_budget.max_tokens}\n"
            f"Query: {query.text}\n"
            f"Injected Procedural Card:\n{card_block}\n"
        )

        try:
            data = self._complete_json(system_prompt, user_prompt)
            outcome_y = 1.0 if float(data.get("outcome_y", 0.0)) >= 0.5 else 0.0
            progress_r = max(0.0, min(1.0, float(data.get("progress_r", outcome_y))))
            calls_used = max(1, min(active_budget.max_calls, int(data.get("calls_used", 1))))
            tokens_used = max(50, min(active_budget.max_tokens, int(data.get("tokens_used", 250))))
            cost_c = 0.5 * (calls_used / float(active_budget.max_calls)) + 0.5 * (
                tokens_used / float(active_budget.max_tokens)
            )
            utility_u = compute_trajectory_utility(outcome_y, progress_r, cost_c)
            note = str(data.get("step_note", "live_llm_rollout"))[:120]
            step = TrajectoryStep(
                step_index=1,
                stage_name="live_eval",
                succeeded=(outcome_y >= 0.5),
                calls_delta=calls_used,
                tokens_delta=tokens_used,
                note=note,
            )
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
                steps=(step,),
            )
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
            if not self.fallback_on_error:
                raise
            return self.simulator.simulate_rollout(query, card, seed=seed, budget=active_budget)
