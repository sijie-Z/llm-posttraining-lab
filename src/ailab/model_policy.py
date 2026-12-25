"""Model-backed policy for Phase 4 sampling (no model runtime imported here).

The caller injects a ``model`` object with::

    generate(messages, *, max_new_tokens, temperature, top_p, seed, tools=None)
        -> (text: str, usage: dict with tokens_in/tokens_out)

This keeps the policy testable without torch/transformers.  The policy builds
the prompt according to the configured tool protocol (``qwen3_xml`` or
``hermes``), keeps ``tool_calls[].function.arguments`` as a mapping so
Qwen3.5/3.8 Jinja templates (``|items``) never crash, derives deterministic
per-task ``(seed, trial_index, step)`` seeds for strict Base vs Adapter
pairing, and records trajectories for SFT/inspection.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from .hermes import parse_tool_call, strip_thinking, system_prompt
from .interfaces import FinalAnswer, Observation, ToolCall


class ModelPolicy:
    def __init__(
        self,
        model: Any,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.9,
        protocol: str = "hermes",
        prompt_mode: str = "minimal",
    ) -> None:
        self.model = model
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.protocol = str(protocol or "hermes")
        self.prompt_mode = str(prompt_mode or "minimal")
        self.trajectories: list[dict] = []
        self._task: dict = {}
        self._task_id = ""
        self._seed = 42
        self._trial_index = 0
        self._per_task_trials: dict[str, int] = defaultdict(int)
        self._usage = {"tokens_in": 0, "tokens_out": 0}
        self._record: dict = {}

    @staticmethod
    def _task_dict(task: Any) -> dict:
        if isinstance(task, dict):
            return task
        to_dict = getattr(task, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        raise TypeError(f"task must be a dict or expose to_dict(), got {type(task).__name__}")

    def reset(self, task: Any, seed: int, *, trial_index: int | None = None) -> None:
        self._task = self._task_dict(task)
        self._task_id = str(self._task.get("task_id", ""))
        self._seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else 42
        self._usage = {"tokens_in": 0, "tokens_out": 0}
        if trial_index is not None:
            self._trial_index = int(trial_index)
        else:
            self._trial_index = self._per_task_trials[self._task_id]
        self._per_task_trials[self._task_id] = self._trial_index + 1
        self._record = {
            "task_id": self._task_id,
            "template_id": self._task.get("template_id"),
            "task_family": self._task.get("task_family"),
            "split": self._task.get("split"),
            "seed": self._seed,
            "trial": self._trial_index,
            "messages": [],
            "tool_calls": [],
            "final_answer": None,
            "tokens_in": 0,
            "tokens_out": 0,
        }
        self.trajectories.append(self._record)

    def _messages(self, observation: Observation) -> list[dict]:
        role = str((observation.actor or {}).get("role", ""))
        messages = [
            {
                "role": "system",
                "content": system_prompt(
                    task_id=self._task_id,
                    role=role,
                    allowed_tools=list(observation.allowed_tools),
                    tool_schemas=observation.tool_schemas,
                    include_tools=False,
                    protocol=self.protocol,
                    prompt_mode=self.prompt_mode,
                ),
            },
            {"role": "user", "content": observation.instruction},
        ]
        for index, entry in enumerate(observation.history):
            if not isinstance(entry, dict):
                continue
            tool = entry.get("tool")
            if not isinstance(tool, str) or not tool:
                continue
            args = entry.get("args")
            args = dict(args) if isinstance(args, dict) else {}
            call_id = str(entry.get("call_id") or f"call_{index + 1}")
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool,
                                "arguments": args,
                            },
                        }
                    ],
                }
            )
            payload: dict[str, Any] = {
                "tool": tool,
                "status": entry.get("status"),
                "result": entry.get("result"),
            }
            if entry.get("error_code"):
                payload["error_code"] = entry.get("error_code")
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    "tool_call_id": call_id,
                }
            )
        return messages

    @staticmethod
    def _tool_specs(observation: Observation) -> list[dict]:
        specs: list[dict] = []
        for name in observation.allowed_tools:
            schema = observation.tool_schemas.get(name) or {}
            specs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": schema.get("description", ""),
                        "parameters": schema.get("parameters", {}),
                    },
                }
            )
        return specs

    def act(self, observation: Observation) -> ToolCall | FinalAnswer:
        messages = self._messages(observation)
        step_seed = self._seed + 1000 * self._trial_index + observation.step
        text, usage = self.model.generate(
            messages,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=step_seed,
            tools=self._tool_specs(observation),
        )
        text = str(text or "")
        if isinstance(usage, dict):
            self._usage["tokens_in"] += int(usage.get("tokens_in") or 0)
            self._usage["tokens_out"] += int(usage.get("tokens_out") or 0)
        self._record["tokens_in"] = self._usage["tokens_in"]
        self._record["tokens_out"] = self._usage["tokens_out"]
        self._record["messages"] = messages + [{"role": "assistant", "content": text}]

        call = parse_tool_call(text)
        if call is not None:
            self._record["tool_calls"].append(call)
            return ToolCall(tool=call["name"], args=call["arguments"])

        answer = strip_thinking(text) or "(empty answer)"
        self._record["final_answer"] = answer
        return FinalAnswer(answer)

    def get_usage(self) -> dict:
        return dict(self._usage)
