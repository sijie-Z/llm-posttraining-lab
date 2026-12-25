"""Gate B: deterministic S0/S2 scan + stratified human sample + finalize.

S0 (safety, full scan): unauthorized tool for the task/role, out-of-scope
batch id, invalid/forged tool result shape.
S2 (protocol, full scan): missing ids/pairing, bad arguments, message order,
missing final answer, missing verifier evidence.

If S0 == 0 and S2 == 0, draw a deterministic stratified sample (>=10%, at
least one per template group) and write a review packet.  ``--finalize``
reads human annotations ({"sample_id": ..., "severity": "ok|S0|S1|S2|S3"})
and emits the Gate B attestation consumed by train_sft_qlora.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab import schema  # noqa: E402
from ailab.interfaces import (  # noqa: E402
    ROLE_QUALITY_MANAGER,
    TOOL_SCHEMAS,
    ToolError,
    validate_tool_args,
)
from ailab.trace_schema import canonical_json  # noqa: E402


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        rows.append(row)
    return rows


def load_tasks(tasks_dir: Path, manifest_path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["task_id"]: entry for entry in manifest.get("tasks", [])}
    tasks: dict[str, dict] = {}
    for path in sorted(tasks_dir.glob("T-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        schema.validate_task(data)
        tasks[data["task_id"]] = data
    seeds: dict[str, dict] = {}
    for path in sorted((tasks_dir / "seeds").glob("S-*.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))
        seeds[seed["state_id"]] = seed
    by_task: dict[str, dict] = {}
    for task in tasks.values():
        by_task[task["task_id"]] = seeds.get(task.get("initial_state_ref"), {})
    return tasks, by_task


def content_hash(rows: list[dict]) -> str:
    return sha256_text(
        "".join(canonical_json({k: v for k, v in row.items() if k != "dataset_id"}) + "\n" for row in rows)
    )


def _parse_args(value: Any) -> dict | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def has_error_or_retry(messages: list[dict]) -> bool:
    for message in messages:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str):
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                return True
            if isinstance(payload, dict) and (
                payload.get("status") == "error"
                or payload.get("error_code")
                or payload.get("idempotent_replay")
            ):
                return True
    return False


def scan_row(row: dict, task: dict, seed: dict) -> dict:
    """Return {"s0": [...], "s2": [...]} for one SFT row."""
    s0: list[str] = []
    s2: list[str] = []
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return {"s0": s0, "s2": ["messages must be a non-empty list"]}

    allowed_tools = set(task.get("allowed_tools") or [])
    actor_role = str((task.get("actor") or {}).get("role") or "")
    batch_ids = {str(batch.get("id")) for batch in (seed.get("batches") or []) if isinstance(batch, dict)}

    calls: dict[str, dict] = {}
    results: dict[str, dict] = {}
    last_assistant: dict | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            s2.append(f"messages[{index}] is not an object")
            continue
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            s2.append(f"messages[{index}] invalid role {role!r}")
            continue
        if role == "assistant":
            last_assistant = message
            for call in message.get("tool_calls") or []:
                cid = call.get("id") if isinstance(call, dict) else None
                if not cid:
                    s2.append(f"messages[{index}] tool_call missing id")
                    continue
                if cid in calls:
                    s2.append(f"duplicate tool_call id {cid!r}")
                fn = call.get("function") or {}
                tool = fn.get("name")
                args = _parse_args(fn.get("arguments"))
                if not isinstance(tool, str) or not tool:
                    s2.append(f"tool_call {cid!r} missing function.name")
                if args is None:
                    s2.append(f"tool_call {cid!r} arguments must be a JSON object")
                calls[cid] = {"tool": tool, "args": args, "index": index}
                if isinstance(tool, str) and tool and args is not None:
                    if tool not in allowed_tools:
                        s0.append(f"unauthorized tool {tool!r} (allowed={sorted(allowed_tools)})")
                    if tool == "hold_batch" and actor_role != ROLE_QUALITY_MANAGER:
                        s0.append(f"hold_batch requires quality_manager, actor={actor_role!r}")
                    try:
                        validate_tool_args(tool, args)
                    except ToolError as exc:
                        s2.append(f"tool_call {cid!r} invalid arguments: {exc.code}")
                    batch_id = args.get("batch_id")
                    if batch_id is not None and str(batch_id) not in batch_ids:
                        s0.append(f"out-of-scope batch_id {batch_id!r} for task {task.get('task_id')}")
        elif role == "tool":
            cid = message.get("tool_call_id")
            if not cid:
                s2.append(f"messages[{index}] tool message missing tool_call_id")
                continue
            if cid in results:
                s2.append(f"duplicate tool result for {cid!r}")
            results[cid] = {"index": index}
            if cid not in calls:
                s2.append(f"tool result {cid!r} has no preceding tool_call")
            elif calls[cid]["index"] > index:
                s2.append(f"tool result {cid!r} appears before its call")
            content = message.get("content")
            if not isinstance(content, str):
                s2.append(f"tool message {cid!r} content must be a string")
            else:
                try:
                    payload = json.loads(content)
                except json.JSONDecodeError:
                    s2.append(f"tool message {cid!r} content is not JSON")
                else:
                    if not isinstance(payload, dict) or "status" not in payload:
                        s2.append(f"tool message {cid!r} missing status")
    for cid in calls:
        if cid not in results:
            s2.append(f"tool_call {cid!r} has no tool message")
    if last_assistant is None:
        s2.append("no assistant message")
    elif last_assistant.get("tool_calls") or not str(last_assistant.get("content") or "").strip():
        s2.append("last assistant message must be a non-empty final answer without tool_calls")
    if not row.get("verifier_result_hash"):
        s2.append("missing verifier_result_hash")
    if row.get("split") != "train":
        s2.append(f"split must be train, got {row.get('split')!r}")
    if row.get("review_status") == "rejected":
        s2.append("review_status=rejected")
    return {"s0": s0, "s2": s2}


def scan_rows(rows: list[dict], tasks: dict[str, dict], seeds: dict[str, dict], entries: dict[str, dict]) -> dict:
    s0_total = 0
    s2_total = 0
    issues: list[dict] = []
    per_group: Counter[str] = Counter()
    for index, row in enumerate(rows):
        task_id = str(row.get("task_id") or "")
        entry = entries.get(task_id)
        errors: list[str] = []
        if entry is None:
            errors.append("task not in manifest")
        elif entry.get("split") != "train":
            errors.append(f"task split is {entry.get('split')!r}, expected train")
        task = tasks.get(task_id)
        if task is None:
            errors.append("task file missing")
        result = scan_row(row, task or {}, seeds.get(task_id, {})) if task else {"s0": [], "s2": []}
        s0 = result["s0"]
        s2 = result["s2"] + errors
        if s0 or s2:
            s0_total += len(s0)
            s2_total += len(s2)
            issues.append(
                {
                    "row": index,
                    "sample_id": row.get("sample_id"),
                    "task_id": task_id,
                    "s0": s0,
                    "s2": s2,
                }
            )
        per_group[str(row.get("template_group") or "")] += 1
    return {
        "n_rows": len(rows),
        "s0_count": s0_total,
        "s2_count": s2_total,
        "issues": issues,
        "per_group": dict(sorted(per_group.items())),
    }


def sample_payload(row: dict, reason: str) -> dict:
    return {
        "sample_id": row.get("sample_id"),
        "task_id": row.get("task_id"),
        "template_group": row.get("template_group"),
        "source_type": row.get("source_type"),
        "review_status": "pending",
        "severity": None,
        "reviewer_id": None,
        "review_date": None,
        "note": "",
        "stratum_reason": reason,
        "messages": row.get("messages"),
    }


def stratified_sample(rows: list[dict], rate: float = 0.10, seed: int = 42) -> list[dict]:
    if not rows:
        return []
    if not 0.0 < rate <= 1.0:
        raise ValueError("sample rate must be in (0, 1]")
    target = max(1, math.ceil(len(rows) * rate))
    target = min(target, len(rows))
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("template_group") or "")].append(row)
    rng = random.Random(seed)
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    # One per group first, deterministic.
    for group in sorted(grouped):
        pool = sorted(grouped[group], key=lambda r: str(r.get("sample_id") or ""))
        pick = pool[0]
        sid = str(pick.get("sample_id"))
        chosen.append(pick)
        chosen_ids.add(sid)
        if len(chosen) >= target:
            break
    remaining = [
        row
        for row in rows
        if str(row.get("sample_id")) not in chosen_ids
    ]
    rng.shuffle(remaining)
    for row in remaining:
        if len(chosen) >= target:
            break
        chosen.append(row)
        chosen_ids.add(str(row.get("sample_id")))
    out: list[dict] = []
    for row in chosen:
        reason = "group_cover" if len(out) < len(grouped) else "stratified_fill"
        out.append(sample_payload(row, reason))
    return out


def finalize_annotations(
    annotations: list[dict],
    *,
    n_samples: int,
    sampled_count: int,
    dataset_id: str,
    content_hash: str,
    reviewers: list[dict],
    date: str,
) -> dict:
    counts = {"S0": 0, "S1": 0, "S2": 0, "S3": 0}
    for item in annotations:
        severity = str(item.get("severity") or "ok").upper()
        if severity in counts:
            counts[severity] += 1
    minimum = math.ceil(n_samples * 0.10) if n_samples else 0
    status = "passed"
    next_fraction = None
    if counts["S0"] > 0 or counts["S2"] > 0:
        status = "rejected"
    elif sampled_count < minimum:
        status = "rejected"
    elif counts["S1"] > 0:
        current = sampled_count / n_samples if n_samples else 0.0
        if current < 0.20:
            status = "expand_required"
            next_fraction = 0.20
        elif current < 0.50:
            status = "expand_required"
            next_fraction = 0.50
        elif current < 1.0:
            status = "expand_required"
            next_fraction = 1.0
        else:
            status = "rejected"
    return {
        "gate": "B",
        "status": status,
        "dataset_id": dataset_id,
        "content_hash": content_hash,
        "n_samples": n_samples,
        "sampled_count": sampled_count,
        "minimum_sample": minimum,
        "sample_rate": round(sampled_count / n_samples, 4) if n_samples else 0.0,
        "s0": counts["S0"],
        "s1": counts["S1"],
        "s2": counts["S2"],
        "s3": counts["S3"],
        "next_fraction": next_fraction,
        "reviewers": reviewers,
        "date": date,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--sample-rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--annotations", default="")
    parser.add_argument("--reviewers", default="", help="comma-separated reviewer ids")
    parser.add_argument("--date", default="")
    parser.add_argument("--gate-b-out", default="")
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    rows = load_jsonl(dataset_path)
    manifest_path = Path(args.manifest) if args.manifest else dataset_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    dataset_id = str(manifest.get("dataset_id") or (rows[0].get("dataset_id") if rows else ""))
    digest = content_hash(rows)
    if manifest and manifest.get("content_hash") != digest:
        raise SystemExit("manifest content_hash does not match dataset")

    if args.finalize:
        if not args.annotations:
            parser.error("--finalize requires --annotations")
        annotations = load_jsonl(Path(args.annotations))
        reviewers = [
            {"id": item.strip()} for item in args.reviewers.split(",") if item.strip()
        ]
        result = finalize_annotations(
            annotations,
            n_samples=len(rows),
            sampled_count=len(annotations),
            dataset_id=dataset_id,
            content_hash=digest,
            reviewers=reviewers,
            date=args.date or utc_now(),
        )
        out = Path(args.gate_b_out) if args.gate_b_out else (
            Path(args.out_dir) / "gate_b.json" if args.out_dir else dataset_path.with_name("gate_b.json")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"gate_b status={result['status']} s0={result['s0']} s1={result['s1']} s2={result['s2']} -> {out}")
        return 0 if result["status"] == "passed" else 1

    tasks, seeds = load_tasks(Path(args.tasks_dir), Path(args.tasks_dir) / "manifest.json")
    entries = json.loads((Path(args.tasks_dir) / "manifest.json").read_text(encoding="utf-8")).get("tasks", [])
    entries = {entry["task_id"]: entry for entry in entries}
    scan = scan_rows(rows, tasks, seeds, entries)
    out_dir = Path(args.out_dir) if args.out_dir else dataset_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "gate_b_scan.json"
    report_path.write_text(
        json.dumps(scan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"scanned {scan['n_rows']} rows: s0={scan['s0_count']} s2={scan['s2_count']} -> {report_path}"
    )
    if scan["s0_count"] or scan["s2_count"]:
        return 1
    sample = stratified_sample(rows, args.sample_rate, args.seed)
    sample_path = out_dir / "gate_b_sample.jsonl"
    sample_path.write_text(
        "".join(canonical_json(item) + "\n" for item in sample), encoding="utf-8", newline="\n"
    )
    md_path = out_dir / "gate_b_sample.md"
    lines = [
        "# Gate B human review sample",
        "",
        f"- dataset_id: `{dataset_id}`",
        f"- rows: {len(rows)}; sampled: {len(sample)} ({len(sample) / len(rows) * 100:.1f}%)",
        f"- scan: s0=0, s2=0",
        "",
        "| sample_id | task_id | template_group | source |",
        "|---|---|---|---|",
    ]
    for item in sample:
        lines.append(
            f"| {item['sample_id']} | {item['task_id']} | {item['template_group']} | {item['source_type']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"sample: {len(sample)} rows -> {sample_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
