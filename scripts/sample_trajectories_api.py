"""Zero-Colab-CU teacher Rejection Sampling via any OpenAI-compatible API.

Sibling script to ``scripts/sample_trajectories.py`` (kept separate so the
hash-locked ``FREEZE_MANIFEST_v35.json`` files remain 100% untouched).

Runs tasks inside the exact same deterministic SQLite sandbox
(``env-v0.4.3-whitelist``) and Verifier (``verifier-v0.4.1``), writing
``attempts.jsonl``, ``trajectories_passed.jsonl``, ``trajectories_failed.jsonl``,
``summary.json``, and ``summary.md`` in the exact schema consumed by
``scripts/filter_rejection_samples.py``.

Examples (API key is read strictly from env var; never pass it on the CLI):
    export DASHSCOPE_API_KEY=...
    python scripts/sample_trajectories_api.py \
        --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --api-key-env DASHSCOPE_API_KEY \
        --model qwen-max \
        --tasks-dir tasks/train_balanced_v3 \
        --manifest tasks/train_balanced_v3/manifest.json \
        --splits train --prompt-mode strong \
        --attempts 4 --temperature 0.7 --top-p 0.9 --max-new-tokens 512 \
        --workers 4 --resume \
        --out ../Data/stage_d_api/teacher-rs-tb3-raw
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ailab.chat_protocol import ModelProfile  # noqa: E402
from ailab.executor import ENV_VERSION, TOOL_IMPL_VERSION  # noqa: E402
from ailab.harness import run_tasks  # noqa: E402
from ailab.hermes import PROMPT_MODES, format_tool_call, system_prompt, system_prompt_hash  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.model_policy import ModelPolicy  # noqa: E402
from ailab.trace_schema import canonical_json  # noqa: E402
from sample_trajectories import (  # noqa: E402
    VERIFIER_VERSION,
    _append_jsonl,
    _enrich_row_flags,
    _load_jsonl,
    _slim_row,
    _trajectory_record,
    load_split,
    utc_now,
    write_summary,
)


def _normalize_messages_for_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal tool_calls arguments dicts to JSON strings for OpenAI APIs."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            tcs = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(raw_args or {}, ensure_ascii=False, sort_keys=True)
                tcs.append(
                    {
                        "id": str(tc.get("id") or "call_1"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": args_str,
                        },
                    }
                )
            out.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tcs,
                }
            )
        else:
            item: dict[str, Any] = {
                "role": role,
                "content": str(msg.get("content") or ""),
            }
            if role == "tool" and msg.get("tool_call_id"):
                item["tool_call_id"] = str(msg["tool_call_id"])
            out.append(item)
    return out


class OpenAICompatModel:
    """Zero-dependency OpenAI-compatible Chat Completions client via urllib."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        timeout: float = 90.0,
        max_retries: int = 4,
        disable_thinking: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        base = api_base.rstrip("/")
        if base.endswith("/chat/completions"):
            self.endpoint = base
        else:
            self.endpoint = f"{base}/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.disable_thinking = bool(disable_thinking)
        self.extra_body = dict(extra_body or {})

    def _request_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, int]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _normalize_messages_for_openai(messages),
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        if float(temperature) > 0:
            payload["top_p"] = float(top_p)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        # Optional seed (some OpenAI-compatible providers ignore unknown fields; keep safe).
        payload["seed"] = int(seed)
        if self.disable_thinking:
            payload["enable_thinking"] = False
        payload.update(self.extra_body)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                data = self._request_once(payload)
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                # Drop optional 'seed' or 'enable_thinking' once if server rejects them with 400.
                if exc.code == 400 and ("seed" in payload or "enable_thinking" in payload):
                    if "seed" in err_body.lower():
                        payload.pop("seed", None)
                        last_err = exc
                        continue
                    if "enable_thinking" in err_body.lower():
                        payload.pop("enable_thinking", None)
                        last_err = exc
                        continue
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 16.0))
                    continue
                raise
        else:
            assert last_err is not None
            raise last_err

        choices = data.get("choices") or []
        if not choices:
            return "", {"tokens_in": 0, "tokens_out": 0}
        msg = (choices[0] or {}).get("message") or {}
        usage_raw = data.get("usage") or {}
        usage = {
            "tokens_in": int(usage_raw.get("prompt_tokens") or 0),
            "tokens_out": int(usage_raw.get("completion_tokens") or 0),
        }

        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            # Harness executes one tool call per turn; format the first call as Hermes XML.
            fn = (tool_calls[0] or {}).get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if not isinstance(args, dict):
                args = {}
            return format_tool_call(name, args), usage

        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict)
            )
        return str(content or ""), usage


def _run_one_task(
    task: dict[str, Any],
    seeds: dict[str, dict],
    model: OpenAICompatModel,
    *,
    attempts: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    prompt_mode: str,
) -> tuple[list[dict], list[dict]]:
    policy = ModelPolicy(
        model,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        protocol="hermes",
        prompt_mode=prompt_mode,
    )
    outcome = run_tasks([task], seeds, policy, trials=attempts, k=1)
    rows = outcome["results"]
    trajs = policy.trajectories[-attempts:]
    for row, trajectory in zip(rows, trajs):
        row["template_group"] = task.get("template_group") or row.get("template_id")
        _enrich_row_flags(row, task, trajectory)
    return rows, trajs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True, help="OpenAI-compatible base URL (e.g. https://api.deepseek.com/v1)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key (never pass key directly)")
    parser.add_argument("--model", required=True, help="Remote teacher model name")
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "train_balanced_v3"))
    parser.add_argument("--manifest", default=str(ROOT / "tasks" / "train_balanced_v3" / "manifest.json"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--splits", default="")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--prompt-mode", default="strong", choices=list(PROMPT_MODES))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--disable-thinking", action="store_true", help="Send enable_thinking=false (for DashScope Qwen3 APIs)")
    parser.add_argument("--extra-body-json", default="", help="Optional JSON object merged into API request body")
    parser.add_argument("--allow-empty-key", action="store_true", help="Allow blank API key (for local mock/vLLM endpoints)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key and not args.allow_empty_key:
        raise SystemExit(
            f"environment variable {args.api_key_env!r} is empty; "
            "set it locally before running (never paste keys into chat)."
        )
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None

    profile = ModelProfile(
        family="openai_api",
        tool_protocol="hermes",
        model_class="auto-causal",
        enable_thinking=(not args.disable_thinking),
    ).validate()

    tasks_dir = Path(args.tasks_dir)
    if args.splits:
        split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
        tasks: list[dict] = []
        seeds: dict[str, dict] = {}
        for split_name in split_names:
            st, ss = load_split(tasks_dir, Path(args.manifest), split_name)
            tasks.extend(st)
            seeds.update(ss)
        args.split = ",".join(split_names)
    else:
        tasks, seeds = load_split(tasks_dir, Path(args.manifest), args.split)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = out_dir / "attempts.jsonl"
    trajectories_path = out_dir / "trajectories_passed.jsonl"
    failed_trajectories_path = out_dir / "trajectories_failed.jsonl"

    results: list[dict] = []
    completed: set[str] = set()
    if args.resume and attempts_path.is_file():
        existing = _load_jsonl(attempts_path)
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in existing:
            by_task[str(row.get("task_id"))].append(row)
        completed = {
            tid for tid, rows in by_task.items() if len(rows) >= args.attempts
        }
        results = [row for tid in completed for row in by_task[tid]]
        attempts_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in results),
            encoding="utf-8",
            newline="\n",
        )
        for p in (trajectories_path, failed_trajectories_path):
            if p.is_file():
                kept = [r for r in _load_jsonl(p) if str(r.get("task_id")) in completed]
                p.write_text(
                    "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept),
                    encoding="utf-8",
                    newline="\n",
                )
        print(f"resume: {len(completed)} task(s) already complete", flush=True)
    else:
        attempts_path.write_text("", encoding="utf-8", newline="\n")
        trajectories_path.write_text("", encoding="utf-8", newline="\n")
        failed_trajectories_path.write_text("", encoding="utf-8", newline="\n")

    pending = [task for task in tasks if str(task.get("task_id")) not in completed]
    started = utc_now()
    start = time.perf_counter()

    model = OpenAICompatModel(
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        disable_thinking=args.disable_thinking,
        extra_body=extra_body,
    )

    sample_sys = system_prompt(
        task_id="T-SAMPLE",
        role="operator",
        allowed_tools=list(TOOL_SCHEMAS),
        tool_schemas=TOOL_SCHEMAS,
        include_tools=True,
        protocol="hermes",
        prompt_mode=args.prompt_mode,
    )
    manifest_bytes = Path(args.manifest).read_bytes() if Path(args.manifest).is_file() else b""
    repro_meta = {
        "system_prompt_hash": system_prompt_hash(sample_sys),
        "system_prompt_chars": len(sample_sys),
        "system_prompt_tokens": None,
        "tool_schema_hash": hashlib.sha256(canonical_json(TOOL_SCHEMAS).encode("utf-8")).hexdigest(),
        "manifest_hash": hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes else None,
        "verifier_version": VERIFIER_VERSION,
        "env_version": ENV_VERSION,
        "tool_impl_version": TOOL_IMPL_VERSION,
        "prompt_mode": args.prompt_mode,
        "enable_thinking": profile.enable_thinking,
        "api_base": args.api_base,
        "teacher_backend": "openai_compat_api",
    }

    sampling_cfg = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "prompt_mode": args.prompt_mode,
        "enable_thinking": profile.enable_thinking,
    }

    # Dummy namespace matching fields expected by sample_trajectories.write_summary.
    summary_args = argparse.Namespace(
        split=args.split,
        attempts=args.attempts,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=False,
        dtype="api",
        prompt_mode=args.prompt_mode,
        enable_thinking="false" if args.disable_thinking else "true",
        reasoning_effort="config",
    )

    lock = threading.Lock()
    done_count = 0

    def _record(task: dict[str, Any], rows: list[dict], trajs: list[dict]) -> None:
        nonlocal done_count
        with lock:
            done_count += 1
            results.extend(rows)
            _append_jsonl(attempts_path, [_slim_row(row) for row in rows])
            _append_jsonl(
                trajectories_path,
                [
                    _trajectory_record(
                        row,
                        trajectory,
                        model_id=args.model,
                        model_revision=None,
                        adapter_path=None,
                        profile=profile,
                        sampling_config=sampling_cfg,
                    )
                    for row, trajectory in zip(rows, trajs)
                    if row.get("passed")
                ],
            )
            _append_jsonl(
                failed_trajectories_path,
                [
                    _trajectory_record(
                        row,
                        trajectory,
                        model_id=args.model,
                        model_revision=None,
                        adapter_path=None,
                        profile=profile,
                        sampling_config=sampling_cfg,
                    )
                    for row, trajectory in zip(rows, trajs)
                    if not row.get("passed")
                ],
            )
            passed = sum(1 for row in rows if row.get("passed"))
            print(
                f"[{done_count}/{len(pending)}] {task['task_id']} {task.get('task_family')} "
                f"{passed}/{args.attempts}",
                flush=True,
            )
            write_summary(
                out_dir,
                model_id=args.model,
                model_revision=None,
                adapter_path=None,
                profile=profile,
                args=summary_args,
                results=results,
                wall_seconds=time.perf_counter() - start,
                started=started,
                repro_meta=repro_meta,
            )

    workers = max(1, int(args.workers))
    if workers == 1:
        for task in pending:
            rows, trajs = _run_one_task(
                task,
                seeds,
                model,
                attempts=args.attempts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                prompt_mode=args.prompt_mode,
            )
            _record(task, rows, trajs)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _run_one_task,
                    task,
                    seeds,
                    model,
                    attempts=args.attempts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    prompt_mode=args.prompt_mode,
                ): task
                for task in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                task = futs[fut]
                rows, trajs = fut.result()
                _record(task, rows, trajs)

    wall_seconds = time.perf_counter() - start
    write_summary(
        out_dir,
        model_id=args.model,
        model_revision=None,
        adapter_path=None,
        profile=profile,
        args=summary_args,
        results=results,
        wall_seconds=wall_seconds,
        started=started,
        repro_meta=repro_meta,
    )
    passed_count = sum(1 for row in results if row.get("passed"))
    print(
        f"summary: {out_dir / 'summary.md'} | passed={passed_count}/{len(results)} | "
        f"wall={wall_seconds:.1f}s | backend=openai_compat_api",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
