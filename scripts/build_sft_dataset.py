"""Build the SFT dataset (sft-v2) from sampled trajectories or smoke references.

Examples:
    # From a sampler run (only split=train, Verifier-passed rows)
    python scripts/build_sft_dataset.py \
        --trajectories ../Data/batch3_sampling/train-9b/trajectories_passed.jsonl \
        --tasks-dir tasks/v0.4 --manifest tasks/v0.4/manifest.json \
        --config configs/sft_9b_qlora.yaml \
        --out ../Data/batch3_training/sft-v1.jsonl

    # PST reference data: run the smoke scripts through the real harness
    python scripts/build_sft_dataset.py \
        --reference tasks/v0.4/smoke.json --split train --limit 12 \
        --out ../Data/batch3_training/pst-ref.jsonl

The builder never truncates a trajectory: over-long samples are dropped and
counted (by real token length when ``--tokenizer`` or ``--config`` is given,
plus ``--max-chars`` guard).  It writes ``<out>.manifest.json`` and
``build_report.json`` next to the JSONL.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab import schema  # noqa: E402
from ailab.chat_protocol import (  # noqa: E402
    ModelProfile,
    profile_from_config,
    tokenize_with_assistant_mask,
)
from ailab.harness import run_tasks  # noqa: E402
from ailab.hermes import format_tool_call  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.model_loader import load_tokenizer  # noqa: E402
from ailab.model_policy import ModelPolicy  # noqa: E402
from ailab.trace_schema import (  # noqa: E402
    TraceValidationError,
    canonical_json,
    canonicalize_trace,
    messages_to_sft,
    sha256_obj,
    sha256_text,
)

BUILDER_VERSION = "sft-builder-0.2"
SFT_SCHEMA_VERSION = "sft-v2"
SOURCE_TYPES = {"reference", "model_generated", "human_corrected", "human_authored"}
REVIEW_STATUSES = {
    "reference",
    "reviewed",
    "sampled_reviewed",
    "not_sampled",
    "unreviewed",
    "rejected",
}
FORBIDDEN_UNAUDITED_BUILD_REVIEWS = {"reviewed", "sampled_reviewed"}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_split(tasks_dir: Path, manifest_path: Path, split: str) -> tuple[list[dict], dict, dict]:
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
    if not tasks:
        raise SystemExit(f"no tasks for split {split!r} in {tasks_dir}")
    return tasks, seeds, entries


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


class ScriptedModel:
    """Replay the v0.4 smoke script through the Hermes path (no model)."""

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


def reference_records(
    tasks: list[dict],
    seeds: dict[str, dict],
    smoke_path: Path,
    *,
    protocol: str = "qwen3_xml",
) -> list[dict]:
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    model = ScriptedModel(smoke)
    policy = ModelPolicy(model, protocol=protocol)
    records: list[dict] = []
    for task in tasks:
        outcome = run_tasks([task], seeds, policy, trials=1, k=1)
        row = outcome["results"][0]
        if not row.get("passed"):
            continue
        trajectory = policy.trajectories[-1]
        records.append(
            {
                "task_id": task["task_id"],
                "template_id": task.get("template_id"),
                "template_group": task.get("template_group"),
                "split": task.get("split"),
                "trial": 0,
                "model": "scripted-reference",
                "model_revision": task.get("dataset_revision"),
                "messages": trajectory.get("messages"),
                "final_answer": trajectory.get("final_answer"),
                "final_state": row.get("snapshot"),
                "tokens_in": row.get("tokens_in"),
                "tokens_out": row.get("tokens_out"),
                "verifier": row.get("verdict"),
                "source_type": "reference",
                "review_status": "reference",
            }
        )
    return records


def _hash_tools(allowed_tools: list[str]) -> str:
    selected = {name: TOOL_SCHEMAS.get(name, {}) for name in allowed_tools}
    return sha256_obj(selected)


def _trace_verifier(record: dict) -> dict | None:
    verifier = record.get("verifier") or record.get("verdict")
    return verifier if isinstance(verifier, dict) else None


def _token_stats(lengths: list[int]) -> dict | None:
    if not lengths:
        return None
    ordered = sorted(lengths)
    n = len(ordered)
    return {
        "n": n,
        "min": ordered[0],
        "p50": ordered[n // 2],
        "p95": ordered[min(n - 1, int(n * 0.95))],
        "max": ordered[-1],
        "gt_1024": sum(1 for x in ordered if x > 1024),
        "gt_2048": sum(1 for x in ordered if x > 2048),
    }


def build_rows(
    records: list[dict],
    *,
    entries: dict[str, dict],
    tasks_by_id: dict[str, dict],
    source_type: str,
    review_status: str,
    max_per_task: int,
    max_chars: int,
    require_tool_call: bool,
    tokenizer: Any = None,
    profile: ModelProfile | dict | str | None = None,
    max_seq_len: int | None = None,
) -> tuple[list[dict], dict]:
    if (
        source_type == "model_generated"
        and review_status in FORBIDDEN_UNAUDITED_BUILD_REVIEWS
    ):
        raise ValueError(
            "build_sft_dataset cannot stamp review_status='reviewed'/'sampled_reviewed' "
            "on model_generated rows without Gate B human annotations; use 'not_sampled'"
        )

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    per_task: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    errors: list[dict] = []
    sft_lengths: list[int] = []
    resolved_profile = (
        profile_from_config(profile) if tokenizer is not None else None
    )

    for record in records:
        task_id = str(record.get("task_id") or "")
        entry = entries.get(task_id)
        if entry is None:
            dropped["unknown_task"] += 1
            continue
        if entry.get("split") != "train":
            dropped["not_train"] += 1
            continue
        if per_task[task_id] >= max_per_task:
            dropped["max_per_task"] += 1
            continue

        enriched = dict(record)
        enriched["split"] = "train"
        enriched["template_group"] = entry.get("template_group") or record.get("template_group")
        try:
            trace = canonicalize_trace(enriched)
            messages = messages_to_sft(record.get("messages") or [])
        except TraceValidationError as exc:
            dropped["trace_invalid"] += 1
            errors.append({"task_id": task_id, "errors": exc.errors})
            continue

        if require_tool_call and not any(m.get("tool_calls") for m in messages):
            dropped["no_tool_call"] += 1
            continue

        task = tasks_by_id.get(task_id, {})
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (TOOL_SCHEMAS.get(name) or {}).get("description", ""),
                    "parameters": (TOOL_SCHEMAS.get(name) or {}).get("parameters", {}),
                },
            }
            for name in task.get("allowed_tools") or []
        ]

        encoded_chars = len(canonical_json(messages)) + len(canonical_json(tools))
        if encoded_chars > max_chars:
            dropped["too_long_chars"] += 1
            continue

        sft_token_count: int | None = None
        supervised_tokens: int | None = None
        if tokenizer is not None:
            tok_res = tokenize_with_assistant_mask(
                tokenizer,
                messages,
                tools=tools,
                profile=resolved_profile,
                seq_len=max_seq_len,
            )
            if tok_res["dropped_too_long"]:
                dropped["too_long_tokens"] += 1
                continue
            if tok_res["supervised_tokens"] <= 0:
                dropped["empty_assistant_mask"] += 1
                continue
            sft_token_count = int(tok_res["token_count"])
            supervised_tokens = int(tok_res["supervised_tokens"])
            sft_lengths.append(sft_token_count)

        digest = trace["trace_hash"]
        key = (task_id, digest)
        if key in seen:
            dropped["duplicate_trace"] += 1
            continue
        seen.add(key)

        system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
        verifier = _trace_verifier(record)
        sampling_total_tokens = (
            int(record.get("tokens_in") or 0) + int(record.get("tokens_out") or 0)
            if record.get("tokens_in") is not None or record.get("tokens_out") is not None
            else None
        )
        row = {
            "schema_version": SFT_SCHEMA_VERSION,
            "sample_id": f"sft-{task_id}-{int(record.get('trial') or 0)}-{digest[:8]}",
            "dataset_id": "pending",
            "task_id": task_id,
            "template_group": entry.get("template_group"),
            "split": "train",
            "source_type": source_type,
            "review_status": review_status,
            "reviewer_id": None,
            "review_date": None,
            "review_findings": None,
            "teacher_model": record.get("model"),
            "teacher_revision": record.get("model_revision"),
            "sampling_config_hash": sha256_obj(record.get("sampling_config") or {}),
            "tool_schema_hash": _hash_tools(list(task.get("allowed_tools") or [])),
            "prompt_hash": sha256_text(str(system)),
            "trace_id": trace.get("trace_id") or "",
            "trace_hash": digest,
            "verifier_version": (verifier or {}).get("version") or task.get("dataset_revision"),
            "verifier_result_hash": sha256_obj(verifier) if verifier else None,
            "sampling_total_tokens": sampling_total_tokens,
            "sft_token_count": sft_token_count,
            "supervised_tokens": supervised_tokens,
            "token_count": sft_token_count,
            "truncation_status": "none",
            "dedup_cluster_id": f"{task_id}:{digest[:12]}",
            "tools": tools,
            "messages": messages,
        }
        rows.append(row)
        per_task[task_id] += 1

    content_hash = sha256_text(
        "".join(
            canonical_json({k: v for k, v in row.items() if k != "dataset_id"}) + "\n"
            for row in rows
        )
    )
    dataset_id = f"sft-v1-{content_hash[:12]}"
    for row in rows:
        row["dataset_id"] = dataset_id

    report = {
        "n_samples": len(rows),
        "n_tasks": len(per_task),
        "n_groups": len({row["template_group"] for row in rows}),
        "per_task": dict(sorted(per_task.items())),
        "dropped": dict(sorted(dropped.items())),
        "errors": errors[:50],
        "token_length_stats": _token_stats(sft_lengths),
        "content_hash": content_hash,
        "dataset_id": dataset_id,
    }
    return rows, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--manifest", default=str(ROOT / "tasks" / "v0.4" / "manifest.json"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--config", default="", help="optional YAML config for tokenizer/profile/seq_len")
    parser.add_argument("--tokenizer", default="", help="optional HF tokenizer id for exact token filtering")
    parser.add_argument("--revision", default="")
    parser.add_argument("--max-seq-len", type=int, default=0, help="drop rows exceeding this token length")
    parser.add_argument("--out", default=str(ROOT.parent / "Data" / "batch3_training" / "sft-v1.jsonl"))
    parser.add_argument("--manifest-out", default="")
    parser.add_argument("--max-per-task", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--source-type", default="", choices=["", *sorted(SOURCE_TYPES)])
    parser.add_argument("--review-status", default="", choices=["", *sorted(REVIEW_STATUSES)])
    parser.add_argument("--require-tool-call", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    if bool(args.trajectories) == bool(args.reference):
        parser.error("provide exactly one of --trajectories or --reference")
    if args.split != "train":
        parser.error("SFT data may only come from split=train")

    cfg: dict[str, Any] = {}
    if args.config:
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not args.tokenizer and cfg.get("model"):
            args.tokenizer = str(cfg["model"])
        if not args.revision and cfg.get("revision"):
            args.revision = str(cfg["revision"])
        if not args.max_seq_len and cfg.get("seq_len"):
            args.max_seq_len = int(cfg["seq_len"])

    profile = profile_from_config(cfg if cfg else (args.tokenizer or "Qwen/Qwen3.5-9B"))
    tokenizer = load_tokenizer(args.tokenizer, revision=args.revision or None) if args.tokenizer else None

    tasks_dir = Path(args.tasks_dir)
    tasks, seeds, entries = load_split(tasks_dir, Path(args.manifest), "train")
    tasks_by_id = {task["task_id"]: task for task in tasks}

    if args.reference:
        records = reference_records(
            tasks, seeds, Path(args.reference), protocol=profile.tool_protocol
        )
        source_type = args.source_type or "reference"
        review_status = args.review_status or "reference"
    else:
        records = load_jsonl(Path(args.trajectories))
        source_type = args.source_type or "model_generated"
        review_status = args.review_status or "not_sampled"

    if args.limit > 0:
        records = records[: args.limit]

    try:
        rows, report = build_rows(
            records,
            entries=entries,
            tasks_by_id=tasks_by_id,
            source_type=source_type,
            review_status=review_status,
            max_per_task=args.max_per_task,
            max_chars=args.max_chars,
            require_tool_call=args.require_tool_call,
            tokenizer=tokenizer,
            profile=profile,
            max_seq_len=args.max_seq_len or None,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not rows:
        raise SystemExit("no SFT rows built; see build_report.json for drop reasons")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(canonical_json(row) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )

    manifest_path = Path(args.manifest_out) if args.manifest_out else out.with_suffix(".manifest.json")
    manifest = {
        "schema_version": SFT_SCHEMA_VERSION,
        "dataset_id": report["dataset_id"],
        "content_hash": report["content_hash"],
        "n_samples": report["n_samples"],
        "n_tasks": report["n_tasks"],
        "n_groups": report["n_groups"],
        "split": "train",
        "source_type": source_type,
        "review_status": review_status,
        "builder_version": BUILDER_VERSION,
        "created_at": utc_now(),
        "task_coverage": report["per_task"],
        "dropped": report["dropped"],
        "token_length_stats": report["token_length_stats"],
        "file": out.name,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report_path = out.with_name("build_report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"built {report['n_samples']} rows / {report['n_tasks']} tasks / "
        f"{report['n_groups']} groups -> {out}"
    )
    print(f"dataset_id={report['dataset_id']} manifest={manifest_path} report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
