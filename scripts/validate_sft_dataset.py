"""Validate an sft-v2 JSONL against the data contract.

Checks (CPU-only by default):
  - schema fields, unique sample_id, split=train;
  - assistant tool_calls have ids; tool messages match one-to-one;
  - arguments are JSON objects (or JSON strings decoding to objects);
  - last message is a non-empty assistant final answer without tool_calls;
  - provenance hashes are present; dataset content hash is recomputable;
  - optional real tokenizer round-trip, assistant-token mask, and protocol
    replay check via ``ailab.chat_protocol`` (no silent truncation at 200 rows).

Examples:
    python scripts/validate_sft_dataset.py \
        --dataset ../Data/batch3_training/sft-v1.jsonl \
        --manifest ../Data/batch3_training/sft-v1.manifest.json

    # With a real tokenizer (CPU or cloud):
    python scripts/validate_sft_dataset.py --dataset ... --config configs/sft_9b_qlora.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.chat_protocol import (  # noqa: E402
    ModelProfile,
    profile_from_config,
    protocol_replay_check,
)
from ailab.model_loader import load_tokenizer  # noqa: E402
from ailab.trace_schema import canonical_json, sha256_text  # noqa: E402

REQUIRED_FIELDS = (
    "schema_version",
    "sample_id",
    "dataset_id",
    "task_id",
    "template_group",
    "split",
    "source_type",
    "review_status",
    "trace_hash",
    "messages",
)
ALLOWED_SOURCE = {"reference", "model_generated", "human_corrected", "human_authored"}
ALLOWED_REVIEW = {
    "reference",
    "reviewed",
    "sampled_reviewed",
    "not_sampled",
    "unreviewed",
    "rejected",
}
ROLES = {"system", "user", "assistant", "tool"}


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
        if not isinstance(row, dict):
            raise SystemExit(f"{path}:{lineno}: row must be an object")
        rows.append(row)
    return rows


def validate_messages(messages: list, row_id: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return [f"{row_id}: messages must be a non-empty list"]
    calls: dict[str, int] = {}
    results: dict[str, int] = {}
    last_assistant: int | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            errors.append(f"{row_id}: messages[{index}] is not an object")
            continue
        role = message.get("role")
        if role not in ROLES:
            errors.append(f"{row_id}: messages[{index}] invalid role {role!r}")
            continue
        if role == "assistant":
            last_assistant = index
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    errors.append(f"{row_id}: messages[{index}] tool_call is not an object")
                    continue
                cid = call.get("id")
                if not cid:
                    errors.append(f"{row_id}: messages[{index}] tool_call missing id")
                    continue
                if cid in calls:
                    errors.append(f"{row_id}: duplicate tool_call id {cid!r}")
                calls[cid] = index
                fn = call.get("function") or {}
                if not fn.get("name"):
                    errors.append(f"{row_id}: tool_call {cid!r} missing function.name")
                args = fn.get("arguments")
                if isinstance(args, dict):
                    pass
                elif isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                    except json.JSONDecodeError:
                        errors.append(f"{row_id}: tool_call {cid!r} arguments is not valid JSON")
                    else:
                        if not isinstance(parsed, dict):
                            errors.append(
                                f"{row_id}: tool_call {cid!r} arguments must decode to an object"
                            )
                else:
                    errors.append(
                        f"{row_id}: tool_call {cid!r} arguments must be a JSON string or object"
                    )
        elif role == "tool":
            cid = message.get("tool_call_id")
            if not cid:
                errors.append(f"{row_id}: messages[{index}] tool message missing tool_call_id")
                continue
            if cid in results:
                errors.append(f"{row_id}: duplicate tool result for {cid!r}")
            results[cid] = index
            if cid not in calls:
                errors.append(f"{row_id}: tool result {cid!r} has no preceding tool_call")
            elif calls[cid] > index:
                errors.append(f"{row_id}: tool result {cid!r} appears before its call")
            if not isinstance(message.get("content"), str):
                errors.append(f"{row_id}: tool message {cid!r} content must be a string")
    for cid in calls:
        if cid not in results:
            errors.append(f"{row_id}: tool_call {cid!r} has no tool message")
    if last_assistant is None:
        errors.append(f"{row_id}: no assistant message")
    else:
        last_msg = messages[-1]
        if (
            not isinstance(last_msg, dict)
            or last_msg.get("role") != "assistant"
            or last_msg.get("tool_calls")
            or not str(last_msg.get("content") or "").strip()
        ):
            errors.append(
                f"{row_id}: final message must be a non-empty assistant final answer without tool_calls"
            )
    return errors


def check_dataset(rows: list[dict], manifest: dict | None, tasks_dir: Path | list[Path] | None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    ids: set[str] = set()
    task_counts: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    sources: Counter[str] = Counter()

    manifest_entries: dict[str, dict] = {}
    if tasks_dir is not None:
        dirs = tasks_dir if isinstance(tasks_dir, list) else [tasks_dir]
        for td in dirs:
            manifest_path = td / "manifest.json"
            if manifest_path.is_file():
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                for entry in data.get("tasks", []):
                    manifest_entries[entry["task_id"]] = entry

    for index, row in enumerate(rows, start=1):
        row_id = str(row.get("sample_id") or f"row#{index}")
        for field in REQUIRED_FIELDS:
            if field not in row:
                errors.append(f"{row_id}: missing field {field!r}")
        if row.get("schema_version") != "sft-v2":
            errors.append(f"{row_id}: schema_version must be 'sft-v2'")
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid:
            errors.append(f"{row_id}: sample_id must be a non-empty string")
        elif sid in ids:
            errors.append(f"{row_id}: duplicate sample_id")
        else:
            ids.add(sid)
        split = row.get("split")
        splits[str(split)] += 1
        if split != "train":
            errors.append(f"{row_id}: split must be 'train', got {split!r}")
        source = row.get("source_type")
        if source not in ALLOWED_SOURCE:
            errors.append(f"{row_id}: invalid source_type {source!r}")
        else:
            sources[str(source)] += 1
        if row.get("review_status") not in ALLOWED_REVIEW:
            errors.append(f"{row_id}: invalid review_status {row.get('review_status')!r}")
        task_id = str(row.get("task_id") or "")
        task_counts[task_id] += 1
        if manifest_entries:
            entry = manifest_entries.get(task_id)
            if entry is None:
                errors.append(f"{row_id}: task {task_id!r} not in manifest")
            elif entry.get("split") != "train":
                errors.append(f"{row_id}: task {task_id!r} is not in split=train")
            elif entry.get("template_group") != row.get("template_group"):
                errors.append(f"{row_id}: template_group mismatch")
        digest = row.get("trace_hash")
        if not isinstance(digest, str) or len(digest) != 64:
            errors.append(f"{row_id}: trace_hash must be a 64-char sha256")
        if row.get("verifier_result_hash") is not None and (
            not isinstance(row["verifier_result_hash"], str)
            or len(row["verifier_result_hash"]) != 64
        ):
            errors.append(f"{row_id}: verifier_result_hash must be sha256 or null")
        errors.extend(validate_messages(row.get("messages"), row_id))

    content_hash = sha256_text(
        "".join(
            canonical_json({k: v for k, v in row.items() if k != "dataset_id"}) + "\n"
            for row in rows
        )
    )
    dataset_ids = {row.get("dataset_id") for row in rows}
    if len(dataset_ids) != 1:
        errors.append(
            f"dataset_id must be identical across rows, got {sorted(map(str, dataset_ids))}"
        )
    else:
        dataset_id = str(next(iter(dataset_ids)))
        if not dataset_id.endswith(content_hash[:12]):
            errors.append(
                f"dataset_id suffix does not match recomputed content hash "
                f"({dataset_id} vs {content_hash[:12]})"
            )
        if manifest and manifest.get("content_hash") != content_hash:
            errors.append("manifest content_hash does not match recomputed content hash")
        if manifest and manifest.get("dataset_id") != dataset_id:
            errors.append("manifest dataset_id does not match rows")

    if task_counts and max(task_counts.values()) > 5:
        errors.append(f"per-task cap exceeded: {max(task_counts.values())} > 5")
    reviews = {row.get("review_status") for row in rows}
    if "rejected" in reviews:
        errors.append("dataset contains review_status=rejected rows")
    if reviews & {"unreviewed", "not_sampled"}:
        warnings.append(
            "dataset contains unreviewed/not_sampled rows; Formal SFT requires passing Gate B attestation"
        )
    return {
        "n_rows": len(rows),
        "n_tasks": len(task_counts),
        "max_per_task": max(task_counts.values()) if task_counts else 0,
        "splits": dict(sorted(splits.items())),
        "sources": dict(sorted(sources.items())),
        "content_hash": content_hash,
        "dataset_id": next(iter(dataset_ids), None),
        "errors": errors,
        "warnings": warnings,
    }


def check_tokenizer(
    rows: list[dict],
    tokenizer_id: str,
    *,
    profile: ModelProfile | dict | str | None = None,
    revision: str | None = None,
    max_rows: int = 0,
    tokenizer_obj: Any = None,
) -> dict:
    """Run full ``chat_protocol`` rendering, assistant-mask, and protocol-replay checks."""
    tokenizer = (
        tokenizer_obj
        if tokenizer_obj is not None
        else load_tokenizer(tokenizer_id, revision=revision)
    )
    resolved = profile_from_config(profile if profile is not None else tokenizer_id)
    subset = rows[:max_rows] if max_rows > 0 else rows
    errors: list[str] = []
    lengths: list[int] = []
    supervised: list[int] = []
    mask_sources: Counter[str] = Counter()

    for row in subset:
        row_id = str(row.get("sample_id") or "?")
        try:
            replay = protocol_replay_check(tokenizer, row, profile=resolved)
        except Exception as exc:
            errors.append(f"{row_id}: protocol replay failed: {type(exc).__name__}: {exc}")
            continue
        mask_sources[str(replay.get("mask_source") or "unknown")] += 1
        if replay.get("token_count") is not None:
            lengths.append(int(replay["token_count"]))
        if replay.get("supervised_tokens") is not None:
            supervised.append(int(replay["supervised_tokens"]))
        if not replay.get("ok"):
            for err in replay.get("errors") or ["unknown replay error"]:
                errors.append(f"{row_id}: {err}")

    lengths.sort()
    supervised.sort()
    n = len(lengths)
    token_stats = (
        {
            "min": lengths[0],
            "p50": lengths[n // 2],
            "p95": lengths[min(n - 1, int(n * 0.95))],
            "max": lengths[-1],
            "gt_1024": sum(1 for x in lengths if x > 1024),
            "gt_2048": sum(1 for x in lengths if x > 2048),
        }
        if n
        else None
    )
    return {
        "checked": len(subset),
        "mask_sources": dict(sorted(mask_sources.items())),
        "token_length_stats": token_stats,
        "supervised_min": supervised[0] if supervised else None,
        "supervised_max": supervised[-1] if supervised else None,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--tasks-dir", action="append", default=[], help="task dir(s) with manifest.json (defaults to tasks/v0.4)")
    parser.add_argument("--config", default="", help="optional YAML config for tokenizer/revision/profile")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--max-rows", type=int, default=0, help="0 = validate all rows")
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config:
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not args.tokenizer and cfg.get("model"):
            args.tokenizer = str(cfg["model"])
        if not args.revision and cfg.get("revision"):
            args.revision = str(cfg["revision"])

    path = Path(args.dataset)
    rows = load_jsonl(path)
    manifest = None
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    tasks_dirs = [Path(p) for p in args.tasks_dir] if args.tasks_dir else [ROOT / "tasks" / "v0.4"]
    report = check_dataset(rows, manifest, tasks_dirs)
    if args.tokenizer:
        report["tokenizer"] = check_tokenizer(
            rows,
            args.tokenizer,
            profile=cfg if cfg else args.tokenizer,
            revision=args.revision or None,
            max_rows=args.max_rows,
        )
        report["errors"].extend(report["tokenizer"]["errors"])
    if args.report:
        Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"rows={report['n_rows']} tasks={report['n_tasks']} "
        f"max/task={report['max_per_task']} errors={len(report['errors'])} "
        f"warnings={len(report['warnings'])}"
    )
    if "tokenizer" in report and report["tokenizer"].get("token_length_stats"):
        print("token_length_stats=", report["tokenizer"]["token_length_stats"])
    for error in report["errors"][:20]:
        print("ERROR", error)
    for warning in report["warnings"][:10]:
        print("WARN", warning)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
