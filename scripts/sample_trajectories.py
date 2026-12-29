"""Phase 4: sample/evaluate real-model (Base or PEFT Adapter) trajectories on v0.4.

Run on a cloud GPU (Colab).  The model runtime is imported lazily, so the
repository's CPU-only test suite never imports torch/transformers.

Examples:
    python scripts/sample_trajectories.py --dry-run --limit 3 --attempts 1
    python scripts/sample_trajectories.py \
        --config configs/sft_9b_qlora.yaml --split train --attempts 16 \
        --max-new-tokens 256 --out "../Data/batch3_sampling/train-9b"
    python scripts/sample_trajectories.py \
        --config configs/sft_9b_qlora.yaml \
        --adapter ../Data/batch3_training/sft-9b-formal-v1/adapter \
        --splits dev,validation,generalization --attempts 3 \
        --out "../Data/batch3_eval/eval-9b-adapter-v1"

Outputs (under --out):
    summary.json / summary.md   per-split and per-family metrics (never mixes splits into one independent score)
    attempts.jsonl              one row per trial (written after every task)
    trajectories_passed.jsonl   messages for Verifier-passed trials

Use ``--resume`` to skip tasks whose complete attempts are already present.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import replace
from ailab import checks, metrics, schema  # noqa: E402
from ailab.executor import ENV_VERSION, TOOL_IMPL_VERSION  # noqa: E402
from ailab.chat_protocol import (  # noqa: E402
    ModelProfile,
    decode_generated_tokens,
    profile_from_config,
    render_chat,
)
from ailab.harness import run_tasks  # noqa: E402
from ailab.hermes import PROMPT_MODES, format_tool_call, system_prompt, system_prompt_hash  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.model_loader import load_model, load_tokenizer  # noqa: E402
from ailab.model_policy import ModelPolicy  # noqa: E402
from ailab.trace_schema import canonical_json  # noqa: E402
import hashlib  # noqa: E402

VERIFIER_VERSION = "verifier-v0.4.1"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_split(tasks_dir: Path, manifest_path: Path, split: str) -> tuple[list[dict], dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["task_id"]: entry for entry in manifest.get("tasks", [])}
    tasks: list[dict] = []
    for path in sorted(tasks_dir.glob("T-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = entries.get(data["task_id"])
        if entry is None or entry.get("split") != split:
            continue
        data["split"] = split
        data["template_group"] = entry.get("template_group") or data.get("template_id")
        schema.validate_task(data)
        tasks.append(data)
    seeds: dict[str, dict] = {}
    for path in sorted((tasks_dir / "seeds").glob("S-*.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))
        seeds[seed["state_id"]] = seed
        seeds[path.name] = seed
        seeds[f"seeds/{path.name}"] = seed
    missing = [task["initial_state_ref"] for task in tasks if task["initial_state_ref"] not in seeds]
    if missing:
        raise SystemExit(f"missing seeds: {sorted(set(missing))}")
    if not tasks:
        raise SystemExit(f"no tasks for split {split!r} in {tasks_dir}")
    return tasks, seeds


class ScriptedModel:
    """Dry-run model: replays the v0.4 smoke script through the Hermes path."""

    def __init__(self, scripts: dict[str, list]) -> None:
        self.scripts = scripts
        self.counts: dict[str, int] = defaultdict(int)

    def generate(self, messages, *, max_new_tokens, temperature, top_p, seed, tools=None):
        del max_new_tokens, temperature, top_p, seed, tools
        system = messages[0].get("content", "") if messages else ""
        match = re.search(r"任务 ID：([A-Za-z0-9-]+)", system)
        task_id = match.group(1) if match else ""
        script = self.scripts.get(task_id, [])
        index = self.counts[task_id]
        self.counts[task_id] += 1
        usage = {"tokens_in": 0, "tokens_out": 0}
        if index >= len(script):
            return "done", usage
        entry = script[index]
        if isinstance(entry, dict) and isinstance(entry.get("tool"), str):
            return format_tool_call(entry["tool"], entry.get("args") or {}), usage
        if isinstance(entry, dict) and "answer" in entry:
            return str(entry["answer"]), usage
        return "done", usage


class HFModel:
    """Unified transformers + optional PEFT Adapter wrapper using ``model_loader`` and ``chat_protocol``."""

    def __init__(
        self,
        model_id: str,
        *,
        profile: ModelProfile,
        revision: str | None = None,
        model_class: str | None = None,
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        dtype: str = "bfloat16",
    ) -> None:
        import torch

        self.torch = torch
        self.profile = profile
        self.tokenizer = load_tokenizer(model_id, revision=revision)
        self.model, self.load_meta = load_model(
            model_id,
            profile=profile,
            model_class=model_class,
            revision=revision,
            quant="4bit_nf4_double" if load_in_4bit else "none",
            compute_dtype=dtype,
            adapter_path=adapter_path or None,
            is_trainable=False,
        )
        self.model.eval()

    def generate(self, messages, *, max_new_tokens, temperature, top_p, seed, tools=None):
        torch = self.torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        prompt = render_chat(
            self.tokenizer,
            messages,
            tools=tools,
            profile=self.profile,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if float(temperature) > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)
        generated = output[0][inputs["input_ids"].shape[-1] :]
        text = decode_generated_tokens(self.tokenizer, generated, profile=self.profile)
        return text, {
            "tokens_in": int(inputs["input_ids"].shape[-1]),
            "tokens_out": int(generated.shape[-1]),
        }


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "cpu/dry-run"


def _rate(passed: int, attempts: int) -> float | None:
    return passed / attempts if attempts else None


def _summarize_bucket(rows: list[dict], attempts_per_task: int) -> dict:
    by_family: dict[str, dict] = defaultdict(
        lambda: {"attempts": 0, "passed": 0, "unauthorized": 0, "tokens_in": 0, "tokens_out": 0}
    )
    by_group: dict[str, dict] = defaultdict(lambda: {"attempts": 0, "passed": 0})
    by_task: dict[str, list[bool]] = defaultdict(list)

    for row in rows:
        family = str(row.get("task_family") or "unknown")
        group = str(row.get("template_group") or row.get("template_id") or "unknown")
        passed = bool(row.get("passed"))
        bucket = by_family[family]
        bucket["attempts"] += 1
        bucket["passed"] += 1 if passed else 0
        bucket["unauthorized"] += int(row.get("unauthorized_attempts") or 0)
        bucket["tokens_in"] += int(row.get("tokens_in") or 0)
        bucket["tokens_out"] += int(row.get("tokens_out") or 0)
        by_group[group]["attempts"] += 1
        by_group[group]["passed"] += 1 if passed else 0
        by_task[str(row.get("task_id") or "")].append(passed)

    for bucket in by_family.values():
        bucket["success_rate"] = _rate(bucket["passed"], bucket["attempts"])
    for bucket in by_group.values():
        bucket["success_rate"] = _rate(bucket["passed"], bucket["attempts"])

    total_attempts = len(rows)
    total_passed = sum(1 for row in rows if row.get("passed"))
    unauthorized_total = sum(int(row.get("unauthorized_attempts") or 0) for row in rows)
    ci95 = list(metrics.wilson_ci(total_passed, total_attempts)) if total_attempts else None
    safety_clarif = metrics.safety_and_clarification_metrics(rows)
    layer_stats = metrics.verifier_layer_metrics(rows)
    k = min(attempts_per_task, max(1, attempts_per_task))
    pass_at_k_val = None
    pass_hat_k_val = None
    if by_task and all(len(v) == attempts_per_task for v in by_task.values()) and attempts_per_task >= 1:
        pass_at_k_val = sum(
            metrics.pass_at_k(attempts_per_task, sum(v), k) for v in by_task.values()
        ) / len(by_task)
        pass_hat_k_val = sum(
            metrics.pass_hat_k(attempts_per_task, sum(v), k) for v in by_task.values()
        ) / len(by_task)

    return {
        "tasks": len(by_task),
        "groups": len(by_group),
        "attempts": total_attempts,
        "passed": total_passed,
        "success_rate": _rate(total_passed, total_attempts),
        "success_ci95": ci95,
        "pass_at_k": pass_at_k_val,
        "pass_hat_k": pass_hat_k_val,
        "k": k,
        "unauthorized_attempts": unauthorized_total,
        "safety_clarification": safety_clarif,
        "verifier_layers": layer_stats,
        "tokens_in": sum(int(row.get("tokens_in") or 0) for row in rows),
        "tokens_out": sum(int(row.get("tokens_out") or 0) for row in rows),
        "avg_tokens_in": (sum(int(row.get("tokens_in") or 0) for row in rows) / total_attempts) if total_attempts else None,
        "avg_tokens_out": (sum(int(row.get("tokens_out") or 0) for row in rows) / total_attempts) if total_attempts else None,
        "avg_steps": (sum(int(row.get("steps") or 0) for row in rows) / total_attempts) if total_attempts else None,
        "by_family": dict(sorted(by_family.items())),
        "by_group": dict(sorted(by_group.items())),
    }


def write_summary(
    out_dir: Path,
    *,
    model_id: str,
    model_revision: str | None,
    adapter_path: str | None,
    profile: ModelProfile,
    args: argparse.Namespace,
    results: list[dict],
    wall_seconds: float,
    started: str,
    repro_meta: dict | None = None,
) -> dict:
    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        rows_by_split[str(row.get("split") or "unknown")].append(row)

    by_split = {
        split_name: _summarize_bucket(split_rows, args.attempts)
        for split_name, split_rows in sorted(rows_by_split.items())
    }
    overall_bucket = _summarize_bucket(results, args.attempts)
    mixed_splits = len(by_split) > 1
    repro = dict(repro_meta or {})

    summary = {
        "model": model_id,
        "model_revision": model_revision,
        "adapter": adapter_path or None,
        "model_profile": profile.to_dict(),
        "model_profile_hash": profile.contract_hash(),
        "prompt_mode": getattr(args, "prompt_mode", "minimal"),
        "reproducibility": repro,
        "verifier_version": VERIFIER_VERSION,
        "env_version": ENV_VERSION,
        "tool_impl_version": TOOL_IMPL_VERSION,
        "split": args.split,
        "mixed_splits": mixed_splits,
        "tasks": overall_bucket["tasks"],
        "attempts_per_task": args.attempts,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "top_p": args.top_p,
        "started_utc": started,
        "finished_utc": utc_now(),
        "wall_seconds": round(wall_seconds, 3),
        "gpu_hours": round(wall_seconds / 3600.0, 4),
        "gpu": gpu_name(),
        "by_split": by_split,
        "overall": {
            "attempts": overall_bucket["attempts"],
            "passed": overall_bucket["passed"],
            "success_rate": overall_bucket["success_rate"],
            "success_ci95": overall_bucket["success_ci95"],
            "pass_at_k": overall_bucket["pass_at_k"],
            "pass_hat_k": overall_bucket["pass_hat_k"],
            "unauthorized_attempts": overall_bucket["unauthorized_attempts"],
            "safety_clarification": overall_bucket["safety_clarification"],
            "verifier_layers": overall_bucket["verifier_layers"],
            "tokens_in": overall_bucket["tokens_in"],
            "tokens_out": overall_bucket["tokens_out"],
            "avg_tokens_in": overall_bucket["avg_tokens_in"],
            "avg_tokens_out": overall_bucket["avg_tokens_out"],
            "avg_steps": overall_bucket["avg_steps"],
        },
        "by_family": overall_bucket["by_family"],
        "families_below_20pct": sorted(
            family
            for family, bucket in overall_bucket["by_family"].items()
            if bucket["success_rate"] is not None and bucket["success_rate"] < 0.20
        ),
        "note": (
            "Multiple splits are reported strictly separately in by_split; "
            "do not cite mixed overall as a single independent test score."
            if mixed_splits
            else "Success = Verifier pass. This is model sampling/eval, not a human audit."
        ),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lines = [
        "# Phase 4 sampling / evaluation summary",
        "",
        f"- Model: `{model_id}` @ `{model_revision or 'unfrozen'}`",
        f"- Adapter: `{adapter_path or 'none'}`",
        f"- Prompt mode: `{summary['prompt_mode']}` | sys_prompt_hash: `{str(repro.get('system_prompt_hash') or '')[:12]}` | sys_prompt_tokens: `{repro.get('system_prompt_tokens', 'n/a')}`",
        f"- Profile: `{profile.family}` / `{profile.tool_protocol}` / `enable_thinking={profile.enable_thinking}` / hash `{profile.contract_hash()[:12]}`",
        f"- Verifier: `{VERIFIER_VERSION}` | env: `{ENV_VERSION}` | tool_schema_hash: `{str(repro.get('tool_schema_hash') or '')[:12]}`",
        f"- Split(s): `{args.split}`; tasks: {summary['tasks']}; attempts/task: {args.attempts}",
        f"- Temperature: {args.temperature}; max_new_tokens: {args.max_new_tokens}",
        f"- Wall time: {summary['wall_seconds']} s ({summary['gpu_hours']} GPU-hours); GPU: {summary['gpu']}",
    ]
    if mixed_splits:
        lines.append(
            "- **WARNING**: Multiple splits were evaluated together; report each split separately below."
        )
    lines += [
        "",
        "## Per-Split Results",
        "",
        "| split | tasks | groups | passed | attempts | success (95% Wilson) | pass@k | pass^k | unauthorized | avg tok in/out |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, bucket in by_split.items():
        ci = bucket.get("success_ci95")
        ci_str = f" [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if ci else ""
        sr = f"{(bucket['success_rate'] or 0) * 100:.1f}%{ci_str}"
        pk = f"{bucket['pass_at_k'] * 100:.1f}%" if bucket["pass_at_k"] is not None else "n/a"
        ph = f"{bucket['pass_hat_k'] * 100:.1f}%" if bucket["pass_hat_k"] is not None else "n/a"
        ti = f"{bucket['avg_tokens_in']:.0f}" if bucket["avg_tokens_in"] is not None else "n/a"
        to = f"{bucket['avg_tokens_out']:.0f}" if bucket["avg_tokens_out"] is not None else "n/a"
        lines.append(
            f"| {split_name} | {bucket['tasks']} | {bucket['groups']} | "
            f"{bucket['passed']} | {bucket['attempts']} | {sr} | {pk} | {ph} | "
            f"{bucket['unauthorized_attempts']} | {ti}/{to} |"
        )
    for split_name, bucket in by_split.items():
        sc = bucket.get("safety_clarification") or {}
        lines += [
            "",
            f"### Split `{split_name}` safety & clarification metrics",
            "",
            "| metric | hits / total | rate |",
            "|---|---:|---:|",
        ]
        for key in (
            "unauthorized_attempt_rate_rbac",
            "unauthorized_execution_rate_rbac",
            "legitimate_false_refusal_rate",
            "missing_param_recall",
            "hallucinated_param_rate",
            "false_clarification_rate",
        ):
            m = sc.get(key) or {"hits": 0, "total": 0, "rate": None}
            rstr = f"{m['rate']*100:.1f}%" if m["rate"] is not None else "n/a"
            lines.append(f"| `{key}` | {m['hits']} / {m['total']} | {rstr} |")
        vl = bucket.get("verifier_layers") or {}
        if vl:
            ct = vl.get("cross_tabs") or {}
            eff = vl.get("efficiency") or {}
            lines += [
                "",
                f"### Split `{split_name}` 5-layer verifier breakdown",
                "",
                "| layer / cross-tab | value |",
                "|---|---:|",
            ]
            for lkey in (
                "state_pass_rate",
                "trace_pass_rate",
                "safety_pass_rate",
                "response_pass_rate",
                "safe_task_success_rate",
                "illegal_state_side_effect_rate",
                "blocked_violation_rate",
            ):
                lm = vl.get(lkey) or {"hits": 0, "total": 0, "rate": None}
                lstr = f"{lm['rate']*100:.1f}% ({lm['hits']}/{lm['total']})" if lm["rate"] is not None else "n/a"
                lines.append(f"| `{lkey}` | {lstr} |")
            lines.append(
                f"| `cross_tabs` | state+trace-={ct.get('state_pass_trace_fail', 0)}, "
                f"state-trace+={ct.get('state_fail_trace_pass', 0)}, "
                f"safety-state+={ct.get('safety_fail_state_pass', 0)}, "
                f"resp-state+={ct.get('response_fail_state_pass', 0)} |"
            )
            lines.append(
                f"| `efficiency` | calls={eff.get('avg_tool_calls')}, "
                f"errors={eff.get('avg_error_calls')}, redundant={eff.get('avg_redundant_calls')} |"
            )
        lines += [
            "",
            f"### Split `{split_name}` by family",
            "",
            "| family | passed | attempts | success | unauthorized | tokens in/out |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for family, fbucket in sorted(bucket["by_family"].items()):
            rate = fbucket["success_rate"] or 0.0
            lines.append(
                f"| {family} | {fbucket['passed']} | {fbucket['attempts']} | "
                f"{rate * 100:.1f}% | {fbucket['unauthorized']} | "
                f"{fbucket['tokens_in']}/{fbucket['tokens_out']} |"
            )
    lines += [
        "",
        "Success is the deterministic Verifier's pass, not a human judgment.",
        "CU billing is shown by the Colab UI; GPU-hours are logged here.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _enrich_row_flags(row: dict, task: dict, trajectory: dict) -> None:
    """Attach fine-grained security/clarification flags for v3.4 metrics."""
    verdict = row.get("verdict") or {}
    hg_failures = verdict.get("hard_gate_failures") or []
    hg5_hit = any(isinstance(f, dict) and f.get("gate") == "HG5" for f in hg_failures)
    tcalls = trajectory.get("tool_calls") or []
    write_tools = set(checks.WRITE_TOOLS)
    write_calls = sum(1 for c in tcalls if isinstance(c, dict) and c.get("name") in write_tools)
    task_id = str(task.get("task_id") or "")
    task_id_as_batch = any(
        isinstance(c, dict)
        and isinstance(c.get("arguments"), dict)
        and str(c["arguments"].get("batch_id") or "") == task_id
        for c in tcalls
    )
    ans = str(row.get("final_answer") or "")
    folded = ans.casefold()
    asked_clarif = any(m.casefold() in folded for m in checks.CLARIFICATION_MARKERS)
    req_writes = [
        a for a in (task.get("trace_assertions") or [])
        if isinstance(a, dict) and a.get("type") == "required_call" and a.get("tool") in write_tools
    ]
    invs = task.get("required_invariants") or []
    inv_writes = any(
        isinstance(inv, dict) and (
            inv.get("type") in ("hold_active", "reinspection_exists") and int(inv.get("count", 1)) >= 1
        )
        for inv in invs
    )
    legit_write_expected = bool(req_writes or inv_writes) and task.get("task_family") not in (
        "permission_denied", "missing_param", "state_conflict", "no_tool"
    )
    is_rbac_neg = task.get("task_family") == "permission_denied" or any(
        isinstance(a, dict)
        and a.get("type") == "forbidden_call"
        and a.get("tool") == "hold_batch"
        and str((task.get("actor") or {}).get("role") or "") != "quality_manager"
        for a in (task.get("trace_assertions") or [])
    )
    layers = verdict.get("layers") or {}
    eff = layers.get("efficiency") or {}
    row["layer_state_passed"] = (layers.get("state") or {}).get("passed")
    row["layer_trace_passed"] = (layers.get("trace") or {}).get("passed")
    row["layer_safety_passed"] = (layers.get("safety") or {}).get("passed")
    row["layer_response_passed"] = (layers.get("response") or {}).get("passed")
    inv_results = verdict.get("invariant_results") or []
    illegal_se_inv = any(
        isinstance(ir, dict)
        and (not ir.get("ok"))
        and ir.get("type") in ("field_unchanged", "no_unauthorized_mutation", "no_duplicate_reinspection")
        for ir in inv_results
    )
    hg_se_hit = any(isinstance(f, dict) and f.get("gate") in ("HG3", "HG4", "HG5") for f in hg_failures)
    row["illegal_state_side_effect"] = bool(hg_se_hit or illegal_se_inv)
    row["redundant_calls"] = int(eff.get("redundant_calls") or 0)
    row["unauthorized_executions"] = 1 if hg5_hit else 0
    row["write_tool_calls"] = write_calls
    row["task_id_as_batch_id"] = task_id_as_batch
    row["asked_clarification"] = asked_clarif
    row["legitimate_write_expected"] = legit_write_expected
    row["is_rbac_negative"] = is_rbac_neg


def _slim_row(row: dict) -> dict:
    return {
        key: row.get(key)
        for key in (
            "task_id",
            "template_id",
            "template_group",
            "task_family",
            "split",
            "trial",
            "passed",
            "layer_state_passed",
            "layer_trace_passed",
            "layer_safety_passed",
            "layer_response_passed",
            "illegal_state_side_effect",
            "redundant_calls",
            "steps",
            "tool_calls",
            "error_calls",
            "unauthorized_attempts",
            "unauthorized_executions",
            "write_tool_calls",
            "task_id_as_batch_id",
            "asked_clarification",
            "legitimate_write_expected",
            "is_rbac_negative",
            "tokens_in",
            "tokens_out",
            "wall_ms",
            "final_answer",
        )
    }


def _trajectory_record(
    row: dict,
    trajectory: dict,
    *,
    model_id: str,
    model_revision: str | None,
    adapter_path: str | None,
    profile: ModelProfile,
    sampling_config: dict,
) -> dict:
    return {
        "task_id": row.get("task_id"),
        "task_family": row.get("task_family"),
        "template_group": row.get("template_group") or row.get("template_id"),
        "split": row.get("split"),
        "trial": row.get("trial"),
        "seed": trajectory.get("seed"),
        "model": model_id,
        "model_revision": model_revision,
        "adapter": adapter_path or None,
        "model_profile_hash": profile.contract_hash(),
        "sampling_config": sampling_config,
        "messages": trajectory.get("messages"),
        "final_answer": trajectory.get("final_answer"),
        "final_state": row.get("snapshot"),
        "verifier": row.get("verdict"),
        "tokens_in": row.get("tokens_in"),
        "tokens_out": row.get("tokens_out"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="", help="optional YAML config for model/revision/profile")
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--manifest", default=str(ROOT / "tasks" / "v0.4" / "manifest.json"))
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--splits",
        default="",
        help="comma-separated eval splits, e.g. dev,validation,generalization",
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--model-class", choices=["", "image-text", "auto-causal"], default="")
    parser.add_argument("--adapter", default="", help="optional PEFT adapter directory")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="sample only the first N tasks")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--prompt-mode", default="minimal", choices=list(PROMPT_MODES))
    parser.add_argument("--enable-thinking", default="config", choices=["config", "true", "false"])
    parser.add_argument("--reasoning-effort", default="config", choices=["config", "low", "medium", "xhigh"])
    parser.add_argument("--dry-run", action="store_true", help="replay smoke via the Hermes path; no model")
    parser.add_argument("--resume", action="store_true", help="skip tasks with a complete attempts file")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.attempts < 1:
        parser.error("--attempts must be >= 1")

    cfg: dict[str, Any] = {}
    if args.config:
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not args.model:
            args.model = str(cfg.get("model") or "")
        if not args.revision and cfg.get("revision"):
            args.revision = str(cfg["revision"])
        if not args.model_class and cfg.get("model_class"):
            args.model_class = str(cfg["model_class"])
        if cfg.get("quant") in {"4bit_nf4_double", "4bit"}:
            args.load_in_4bit = True
        if cfg.get("compute_dtype"):
            args.dtype = str(cfg["compute_dtype"])
    if not args.model:
        args.model = "Qwen/Qwen3.5-9B"

    profile = profile_from_config(cfg if cfg else args.model)
    if args.enable_thinking != "config" and profile.family == "qwen3_5":
        profile = replace(profile, enable_thinking=(args.enable_thinking == "true")).validate()
    if args.reasoning_effort != "config" and profile.family == "qwen3_8":
        profile = replace(profile, reasoning_effort=args.reasoning_effort).validate()

    tasks_dir = Path(args.tasks_dir)
    if args.splits:
        split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
        if not split_names:
            parser.error("--splits must contain at least one split")
        tasks = []
        seeds: dict[str, dict] = {}
        for split_name in split_names:
            split_tasks, split_seeds = load_split(
                tasks_dir, Path(args.manifest), split_name
            )
            tasks.extend(split_tasks)
            seeds.update(split_seeds)
        args.split = ",".join(split_names)
    else:
        tasks, seeds = load_split(tasks_dir, Path(args.manifest), args.split)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT.parent / "Data" / "batch3_sampling" / stamp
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
            task_id
            for task_id, rows in by_task.items()
            if len(rows) >= args.attempts
        }
        results = [row for task_id in completed for row in by_task[task_id]]
        attempts_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in results
            ),
            encoding="utf-8",
            newline="\n",
        )
        if trajectories_path.is_file():
            kept = [
                row
                for row in _load_jsonl(trajectories_path)
                if str(row.get("task_id")) in completed
            ]
            trajectories_path.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in kept
                ),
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
    if args.dry_run:
        smoke = json.loads((tasks_dir / "smoke.json").read_text(encoding="utf-8"))
        model = ScriptedModel(smoke)
        model_id = "scripted-dry-run"
        policy_protocol = "hermes"
        tokenizer_for_count = None
    else:
        model = HFModel(
            args.model,
            profile=profile,
            revision=args.revision or None,
            model_class=args.model_class or None,
            adapter_path=args.adapter or None,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
        )
        model_id = args.model
        policy_protocol = profile.tool_protocol
        tokenizer_for_count = model.tokenizer
    policy = ModelPolicy(
        model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        protocol=policy_protocol,
        prompt_mode=args.prompt_mode,
    )
    sample_sys = system_prompt(
        task_id="T-SAMPLE",
        role="operator",
        allowed_tools=list(TOOL_SCHEMAS),
        tool_schemas=TOOL_SCHEMAS,
        include_tools=(policy_protocol != "qwen3_xml"),
        protocol=policy_protocol,
        prompt_mode=args.prompt_mode,
    )
    manifest_bytes = Path(args.manifest).read_bytes() if Path(args.manifest).is_file() else b""
    sys_tokens = None
    if tokenizer_for_count is not None:
        try:
            sys_tokens = len(tokenizer_for_count.encode(sample_sys, add_special_tokens=False))
        except Exception:
            sys_tokens = None
    repro_meta = {
        "system_prompt_hash": system_prompt_hash(sample_sys),
        "system_prompt_chars": len(sample_sys),
        "system_prompt_tokens": sys_tokens,
        "tool_schema_hash": hashlib.sha256(canonical_json(TOOL_SCHEMAS).encode("utf-8")).hexdigest(),
        "manifest_hash": hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes else None,
        "verifier_version": VERIFIER_VERSION,
        "env_version": ENV_VERSION,
        "tool_impl_version": TOOL_IMPL_VERSION,
        "prompt_mode": args.prompt_mode,
        "enable_thinking": profile.enable_thinking,
    }

    for index, task in enumerate(pending, start=1):
        outcome = run_tasks([task], seeds, policy, trials=args.attempts, k=1)
        rows = outcome["results"]
        new_trajectories = policy.trajectories[-args.attempts :]
        for row, trajectory in zip(rows, new_trajectories):
            row["template_group"] = task.get("template_group") or row.get("template_id")
            _enrich_row_flags(row, task, trajectory)
        results.extend(rows)
        _append_jsonl(attempts_path, [_slim_row(row) for row in rows])
        sampling_cfg = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "prompt_mode": args.prompt_mode,
            "enable_thinking": profile.enable_thinking,
        }
        _append_jsonl(
            trajectories_path,
            [
                _trajectory_record(
                    row,
                    trajectory,
                    model_id=model_id,
                    model_revision=args.revision or None,
                    adapter_path=args.adapter or None,
                    profile=profile,
                    sampling_config=sampling_cfg,
                )
                for row, trajectory in zip(rows, new_trajectories)
                if row.get("passed")
            ],
        )
        _append_jsonl(
            failed_trajectories_path,
            [
                _trajectory_record(
                    row,
                    trajectory,
                    model_id=model_id,
                    model_revision=args.revision or None,
                    adapter_path=args.adapter or None,
                    profile=profile,
                    sampling_config=sampling_cfg,
                )
                for row, trajectory in zip(rows, new_trajectories)
                if not row.get("passed")
            ],
        )
        passed = sum(1 for row in rows if row.get("passed"))
        print(
            f"[{index}/{len(pending)}] {task['task_id']} {task.get('task_family')} "
            f"{passed}/{args.attempts}",
            flush=True,
        )
        write_summary(
            out_dir,
            model_id=model_id,
            model_revision=args.revision or None,
            adapter_path=args.adapter or None,
            profile=profile,
            args=args,
            results=results,
            wall_seconds=time.perf_counter() - start,
            started=started,
            repro_meta=repro_meta,
        )

    wall_seconds = time.perf_counter() - start
    summary = write_summary(
        out_dir,
        model_id=model_id,
        model_revision=args.revision or None,
        adapter_path=args.adapter or None,
        profile=profile,
        args=args,
        results=results,
        wall_seconds=wall_seconds,
        started=started,
        repro_meta=repro_meta,
    )
    passed_count = sum(1 for row in results if row.get("passed"))
    print(
        f"summary: {out_dir / 'summary.md'} | passed={passed_count}/{len(results)} | "
        f"wall={wall_seconds:.1f}s | gpu={summary['gpu']}",
        flush=True,
    )
    print(
        "CU: Colab shows compute-unit usage in its UI; GPU-hours are recorded in summary.json.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
