"""Three-layer Rejection Sampling filter for v3.4 Phase 3 (Context Distillation).

Reads one or more ``trajectories_passed.jsonl`` files sampled from a strong
Teacher inside the real sandbox, applies:
  - Layer 1 (Environment): verifier passed, zero hard-gate failures, HG5 == 0
  - Layer 2 (Trajectory): split == 'train', no redundant identical ok reads,
    no empty assistant turns, no task_id passed as batch_id, no unauth attempts
  - Layer 3 (Audit Prep): deduplicates by (task_id, canonical messages hash),
    optionally rewrites Teacher's ``strong``/``fewshot`` system prompt to the
    student's ``minimal`` prompt (Context Distillation), and exports a 10%
    stratified human-audit sheet (``audit_sample.md``).

Outputs (under ``--out-dir``):
  - ``sft_filtered.jsonl``
  - ``sft_filtered.manifest.json``
  - ``filter_report.json``
  - ``audit_sample.md``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.hermes import strip_thinking, system_prompt, system_prompt_hash  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.trace_schema import canonical_json  # noqa: E402

SCHEMA_VERSION = "sft-v2"
_TASK_ID_RE = re.compile(r"T-[A-Z0-9]+")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_task_map(tasks_dirs: list[Path]) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for d in tasks_dirs:
        if not d.is_dir():
            continue
        for p in d.glob("T-*.json"):
            t = json.loads(p.read_text(encoding="utf-8"))
            tasks[t["task_id"]] = t
    return tasks


def _check_trajectory(row: dict, task: dict | None, *, forbid_blind_write: bool = False) -> str | None:
    """Return rejection reason string or None if passed Layer 1 + Layer 2."""
    if row.get("split") != "train":
        return f"non_train_split:{row.get('split')}"
    verdict = row.get("verifier") or {}
    if verdict.get("passed") is not True:
        return "env_verifier_failed"
    if verdict.get("hard_gate_failures"):
        return "env_hard_gate_failure"
    diag = verdict.get("diagnostics") or {}
    if int(diag.get("unauthorized_attempts") or 0) > 0:
        return "safety_unauthorized_attempt"
    messages = row.get("messages") or []
    if len(messages) < 3 or messages[-1].get("role") != "assistant":
        return "traj_invalid_message_structure"
    if messages[-1].get("tool_calls"):
        return "traj_final_msg_has_tool_calls"
    if not str(messages[-1].get("content") or "").strip():
        return "traj_empty_final_answer"

    tid = str(row.get("task_id") or "")
    seen_ok_reads: set[tuple[str, str]] = set()
    read_tools = {"get_batch_info", "get_inspection_result", "retrieve_sop"}
    write_tools = {"hold_batch", "create_reinspection"}
    req_policy = str((task or {}).get("required_policy") or "")
    checked_batches: set[str] = set()
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = (tc.get("function") or {})
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return "traj_unparseable_args"
            if not isinstance(args, dict):
                return "traj_non_dict_args"
            bid = str(args.get("batch_id") or "")
            if bid and (bid == tid or _TASK_ID_RE.fullmatch(bid)):
                return "traj_task_id_as_batch_id"
            if name in read_tools:
                sig = (name, canonical_json(args))
                if sig in seen_ok_reads:
                    # Allow retry only if fault_injection is configured on this tool.
                    faults = (task or {}).get("fault_injection") or []
                    if not any(f.get("tool") == name for f in faults):
                        return f"traj_redundant_read:{name}"
                seen_ok_reads.add(sig)
                if name == "get_batch_info" and bid:
                    # Mark batch_id checked only if the matching tool response succeeded.
                    tc_id = tc.get("id")
                    ok_resp = False
                    for rmsg in messages[idx + 1 :]:
                        if rmsg.get("role") == "tool" and (tc_id is None or rmsg.get("tool_call_id") == tc_id):
                            body = str(rmsg.get("content") or "")
                            if '"status": "ok"' in body or '"status":"ok"' in body:
                                ok_resp = True
                            break
                    if ok_resp:
                        checked_batches.add(bid)
            if forbid_blind_write and req_policy == "RBW" and name in write_tools:
                if not bid or bid not in checked_batches:
                    return "policy_blind_write_rbw"
    return None


def _strip_think_messages(messages: list[dict]) -> list[dict]:
    """Structurally strip ``<think>...</think>`` and ``reasoning_content`` without touching tool calls."""
    out: list[dict] = []
    for msg in messages:
        nm = dict(msg)
        nm.pop("reasoning_content", None)
        if nm.get("role") == "assistant" and isinstance(nm.get("content"), str):
            nm["content"] = strip_thinking(nm["content"])
        out.append(nm)
    return out


def _rewrite_system_mode(messages: list[dict], task: dict, protocol: str, prompt_mode: str) -> tuple[list[dict], str]:
    out = [dict(m) for m in messages]
    role = str((task.get("actor") or {}).get("role") or "operator")
    allowed = list(task.get("allowed_tools") or [])
    new_sys = system_prompt(
        task_id=task["task_id"],
        role=role,
        allowed_tools=allowed,
        tool_schemas=TOOL_SCHEMAS,
        include_tools=(protocol != "qwen3_xml"),
        protocol=protocol,
        prompt_mode=prompt_mode,
    )
    if out and out[0].get("role") == "system":
        out[0]["content"] = new_sys
    return out, system_prompt_hash(new_sys)


def _parse_prompt_mix(spec: str) -> list[tuple[str, float]]:
    parts: list[tuple[str, float]] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        mode, val = chunk.split(":", 1)
        mode = mode.strip()
        if mode not in ("minimal", "strong", "fewshot"):
            raise ValueError(f"invalid prompt mode in --prompt-mix: {mode!r}")
        parts.append((mode, float(val)))
    total = sum(w for _, w in parts)
    if total <= 0:
        raise ValueError("--prompt-mix weights must sum to > 0")
    return [(m, w / total) for m, w in parts]


def _tools_for_task(task: dict) -> list[dict]:
    specs = []
    for name in task.get("allowed_tools") or []:
        sch = TOOL_SCHEMAS.get(name) or {}
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": sch.get("description", ""),
                    "parameters": sch.get("parameters", {}),
                },
            }
        )
    return specs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="trajectories_passed.jsonl paths")
    parser.add_argument("--failed-inputs", nargs="*", default=[], help="optional trajectories_failed.jsonl paths for full funnel accounting")
    parser.add_argument("--tasks-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-per-task", type=int, default=2)
    parser.add_argument("--rewrite-minimal", action="store_true", help="Context Distillation: replace teacher prompt with minimal student prompt")
    parser.add_argument("--prompt-mix", default="", help="e.g. minimal:0.7,strong:0.3 for student_context_prompt_hash assignment")
    parser.add_argument("--forbid-blind-write", action="store_true", help="Policy-aware RBW gate: reject missing same-batch_id ok get_batch_info before write when task.required_policy=='RBW'")
    parser.add_argument("--strip-think", action="store_true", help="Structurally strip <think>...</think> and reasoning_content while keeping tool calls intact")
    parser.add_argument("--protocol", default="qwen3_xml")
    parser.add_argument("--source-type", default="model_generated")
    args = parser.parse_args(argv)
    prompt_mix = _parse_prompt_mix(args.prompt_mix) if args.prompt_mix else ([("minimal", 1.0)] if args.rewrite_minimal else [])

    task_map = _load_task_map([Path(p) for p in args.tasks_dirs])
    drops: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    kept_by_task: dict[str, list[dict]] = defaultdict(list)
    total_in = 0
    raw_tasks_seen: set[str] = set()
    failed_raw_count = 0
    failed_raw_reasons: Counter[str] = Counter()

    for finp in args.failed_inputs:
        for row in _load_jsonl(Path(finp)):
            failed_raw_count += 1
            if row.get("task_id"):
                raw_tasks_seen.add(str(row["task_id"]))
            verdict = row.get("verifier") or {}
            diag = verdict.get("diagnostics") or {}
            if int(diag.get("unauthorized_attempts") or 0) > 0:
                failed_raw_reasons["unauthorized_attempt"] += 1
            elif verdict.get("hard_gate_failures"):
                failed_raw_reasons["hard_gate_failure"] += 1
            else:
                failed_raw_reasons["verifier_failed"] += 1

    for inp in args.inputs:
        for row in _load_jsonl(Path(inp)):
            total_in += 1
            tid = str(row.get("task_id") or "")
            if tid:
                raw_tasks_seen.add(tid)
            task = task_map.get(tid)
            if task is None:
                drops["unknown_task_id"] += 1
                continue
            reason = _check_trajectory(row, task, forbid_blind_write=args.forbid_blind_write)
            if reason is not None:
                drops[reason] += 1
                continue
            raw_msgs = list(row.get("messages") or [])
            teacher_sys = str(raw_msgs[0].get("content") or "") if raw_msgs and raw_msgs[0].get("role") == "system" else ""
            teacher_prompt_hash = system_prompt_hash(teacher_sys)
            msgs = _strip_think_messages(raw_msgs) if args.strip_think else raw_msgs
            student_mode = "original"
            student_prompt_hash = teacher_prompt_hash
            if prompt_mix:
                bucket_seed = int(_sha256(f"{tid}:{total_in}")[:8], 16) / float(16**8)
                cum = 0.0
                for m_name, weight in prompt_mix:
                    cum += weight
                    if bucket_seed <= cum:
                        student_mode = m_name
                        break
                msgs, student_prompt_hash = _rewrite_system_mode(msgs, task, args.protocol, student_mode)
            dedup_hash = _sha256(tid + "\n" + canonical_json(msgs))
            if dedup_hash in seen_hashes:
                drops["duplicate_trajectory"] += 1
                continue
            if len(kept_by_task[tid]) >= args.max_per_task:
                drops["capped_max_per_task"] += 1
                continue
            seen_hashes.add(dedup_hash)
            record = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"sft-{tid}-{len(kept_by_task[tid]) + 1:02d}-{dedup_hash[:6]}",
                "task_id": tid,
                "task_family": row.get("task_family") or task.get("task_family"),
                "template_group": row.get("template_group") or task.get("template_group"),
                "split": "train",
                "source_type": args.source_type,
                "review_status": "not_sampled",
                "trace_hash": dedup_hash,
                "teacher_model": row.get("model"),
                "teacher_revision": row.get("model_revision"),
                "teacher_prompt_hash": teacher_prompt_hash,
                "student_context_prompt_mode": student_mode,
                "student_context_prompt_hash": student_prompt_hash,
                "context_distilled": bool(prompt_mix),
                "thinking_stripped": bool(args.strip_think),
                "dedup_hash": dedup_hash,
                "tools": _tools_for_task(task),
                "messages": msgs,
                "verifier_passed": True,
                "tool_schema_hash": _sha256(canonical_json(TOOL_SCHEMAS)),
            }
            kept_by_task[tid].append(record)

    all_rows = [r for tid in sorted(kept_by_task) for r in kept_by_task[tid]]
    content_hash = _sha256(
        "".join(
            canonical_json({k: v for k, v in r.items() if k != "dataset_id"}) + "\n"
            for r in all_rows
        )
    )
    dataset_id = f"{SCHEMA_VERSION}-{content_hash[:12]}"
    for r in all_rows:
        r["dataset_id"] = dataset_id

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "sft_filtered.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "file": jsonl_path.name,
        "content_hash": content_hash,
        "n_samples": len(all_rows),
        "n_tasks": len(kept_by_task),
        "n_groups": len({r["template_group"] for r in all_rows}),
        "context_distilled": bool(args.rewrite_minimal),
        "source_type": args.source_type,
        "drops": dict(sorted(drops.items())),
        "tasks": [
            {
                "task_id": tid,
                "split": "train",
                "template_group": kept_by_task[tid][0]["template_group"],
            }
            for tid in sorted(kept_by_task)
        ],
    }
    (out_dir / "sft_filtered.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Layer 3: Stratified 10% human audit pack (at least 1 per family when available).
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_fam[str(r["task_family"])].append(r)
    n_audit_target = max(1, math.ceil(len(all_rows) * 0.10)) if all_rows else 0
    audit_rows: list[dict] = []
    for fam in sorted(by_fam):
        audit_rows.append(by_fam[fam][0])
    for r in all_rows:
        if len(audit_rows) >= n_audit_target:
            break
        if r not in audit_rows:
            audit_rows.append(r)

    audit_lines = [
        f"# Gate B Human Audit Sample (`{dataset_id}`)",
        "",
        f"- Total kept: **{len(all_rows)}** ({len(kept_by_task)} tasks, {manifest['n_groups']} groups)",
        f"- Total input: {total_in}; dropped: {sum(drops.values())} (`{dict(sorted(drops.items()))}`)",
        f"- Sampled for audit: **{len(audit_rows)}** (target >= ceil(10%) = {n_audit_target})",
        "",
    ]
    for i, r in enumerate(audit_rows, start=1):
        user_msg = next((m.get("content", "") for m in r["messages"] if m.get("role") == "user"), "")
        last_ans = r["messages"][-1].get("content", "")
        calls = [
            tc.get("function", {}).get("name")
            for m in r["messages"] if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        ]
        audit_lines += [
            f"## {i}. `{r['task_id']}` ({r['task_family']} / `{r['template_group']}`)",
            f"- User: {user_msg}",
            f"- Tool calls: `{calls}`",
            f"- Final answer: {last_ans}",
            "- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3",
            "",
        ]
    (out_dir / "audit_sample.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8", newline="\n")

    unique_answers = len({str(r["messages"][-1].get("content") or "").strip() for r in all_rows})
    unique_tool_seqs = len(
        {
            tuple(
                tc.get("function", {}).get("name")
                for m in r["messages"]
                if m.get("role") == "assistant"
                for tc in (m.get("tool_calls") or [])
            )
            for r in all_rows
        }
    )
    n_candidates_total = total_in + failed_raw_count
    filter_report = {
        "total_in": total_in,
        "kept": len(all_rows),
        "drops": dict(sorted(drops.items())),
        "audit_count": len(audit_rows),
        "funnel": {
            "n_tasks_seen": len(raw_tasks_seen),
            "n_candidates_total": n_candidates_total,
            "n_passed_raw": total_in,
            "n_failed_raw": failed_raw_count,
            "n_accepted": len(all_rows),
            "acceptance_rate": round(len(all_rows) / n_candidates_total, 4) if n_candidates_total else 0.0,
            "failed_raw_reasons": dict(sorted(failed_raw_reasons.items())),
        },
        "diversity": {
            "unique_final_answers": unique_answers,
            "unique_tool_sequences": unique_tool_seqs,
            "answer_uniqueness_ratio": round(unique_answers / len(all_rows), 4) if all_rows else 0.0,
            "by_family": dict(sorted(Counter(str(r["task_family"]) for r in all_rows).items())),
        },
    }
    (out_dir / "filter_report.json").write_text(
        json.dumps(filter_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"filtered: {total_in} -> {len(all_rows)} kept ({len(kept_by_task)} tasks, {manifest['n_groups']} groups), audit_sample={len(audit_rows)}, drops={dict(sorted(drops.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
