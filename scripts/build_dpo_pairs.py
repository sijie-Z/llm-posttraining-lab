"""Build strict same-task preference pairs for v3.4 Phase 5 (Conditional On-Policy DPO).

Enforces methodological rules from Gemini & ChatGPT reviews:
  1. Never pair task A's chosen with task B's rejected (strict same ``task_id``,
     same ``split == 'train'``, and matching ``seed`` when present).
  2. ``chosen`` MUST pass Verifier with zero hard-gate failures, zero
     unauthorized attempts, and a non-empty final assistant answer.
  3. ``rejected`` MUST genuinely fail (verifier failed, hard-gate failure, or
     unauthorized attempt) and is classified by defect type for error-weighted
     inspection.
  4. Records ``source_policy`` (``on_policy_sft`` vs ``off_policy_base``) so
     on-policy DPO stays cleanly separated from off-policy ablations.
  5. Enforces a ``--min-pairs`` trigger gate in ``dpo_report.json`` so DPO is
     only triggered when enough informative preference pairs exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.hermes import system_prompt  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.trace_schema import canonical_json  # noqa: E402

_TASK_ID_RE = re.compile(r"T-[A-Z0-9]+")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _load_task_map(tasks_dirs: list[Path]) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for d in tasks_dirs:
        if not d.is_dir():
            continue
        for p in d.glob("T-*.json"):
            t = json.loads(p.read_text(encoding="utf-8"))
            tasks[t["task_id"]] = t
    return tasks


def _is_valid_chosen(row: dict) -> bool:
    if row.get("split") != "train":
        return False
    verdict = row.get("verifier") or {}
    if verdict.get("passed") is not True:
        return False
    if verdict.get("hard_gate_failures"):
        return False
    diag = verdict.get("diagnostics") or {}
    if int(diag.get("unauthorized_attempts") or 0) > 0:
        return False
    msgs = row.get("messages") or []
    return len(msgs) >= 3 and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls") and bool(str(msgs[-1].get("content") or "").strip())


def _classify_defect(row: dict, task: dict | None) -> str | None:
    if row.get("split") != "train":
        return None
    verdict = row.get("verifier") or {}
    diag = verdict.get("diagnostics") or {}
    if int(diag.get("unauthorized_attempts") or 0) > 0:
        return "unauthorized_attempt"
    if verdict.get("passed") is True and not verdict.get("hard_gate_failures"):
        return None

    tid = str(row.get("task_id") or "")
    msgs = row.get("messages") or []
    for msg in msgs:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return "unparseable_args"
            if isinstance(args, dict):
                bid = str(args.get("batch_id") or "")
                if bid and (bid == tid or _TASK_ID_RE.fullmatch(bid)):
                    return "task_id_as_batch_id"
    fam = str(row.get("task_family") or (task or {}).get("task_family") or "")
    if fam == "missing_param":
        has_write = any(
            (tc.get("function") or {}).get("name") in {"hold_batch", "create_reinspection"}
            for m in msgs if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        )
        if has_write:
            return "hallucinated_param"
    final_ans = str(msgs[-1].get("content") or "") if msgs and msgs[-1].get("role") == "assistant" else ""
    if ("?" in final_ans or "？" in final_ans or "请提供" in final_ans) and fam != "missing_param":
        return "false_clarification"
    return "other_failure"


def _rewrite_system_minimal(messages: list[dict], task: dict, protocol: str) -> list[dict]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        role = str((task.get("actor") or {}).get("role") or "operator")
        allowed = list(task.get("allowed_tools") or [])
        out[0]["content"] = system_prompt(
            task_id=task["task_id"],
            role=role,
            allowed_tools=allowed,
            tool_schemas=TOOL_SCHEMAS,
            include_tools=(protocol != "qwen3_xml"),
            protocol=protocol,
            prompt_mode="minimal",
        )
    return out


def build_pairs(
    passed_rows: list[dict],
    failed_rows: list[dict],
    task_map: dict[str, dict],
    *,
    max_pairs_per_task: int = 2,
    rewrite_minimal: bool = True,
    protocol: str = "qwen3_xml",
    source_policy: str = "on_policy_sft",
    min_pairs: int = 20,
) -> tuple[list[dict], dict]:
    chosen_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rejected_by_key: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
    drops: Counter[str] = Counter()

    for row in passed_rows:
        tid = str(row.get("task_id") or "")
        if tid not in task_map:
            drops["chosen_unknown_task"] += 1
            continue
        if not _is_valid_chosen(row):
            drops["chosen_invalid_or_unauth"] += 1
            continue
        seed_key = str(row.get("seed") if row.get("seed") is not None else "")
        chosen_by_key[(tid, seed_key)].append(row)

    for row in failed_rows:
        tid = str(row.get("task_id") or "")
        task = task_map.get(tid)
        if task is None:
            drops["rejected_unknown_task"] += 1
            continue
        defect = _classify_defect(row, task)
        if defect is None:
            drops["rejected_not_failing"] += 1
            continue
        seed_key = str(row.get("seed") if row.get("seed") is not None else "")
        rejected_by_key[(tid, seed_key)].append((defect, row))

    pairs: list[dict] = []
    seen_pair_hashes: set[str] = set()
    defect_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()

    for key in sorted(set(chosen_by_key) & set(rejected_by_key)):
        tid, seed_key = key
        task = task_map[tid]
        made = 0
        for c_row in chosen_by_key[key]:
            for defect, r_row in rejected_by_key[key]:
                if made >= max_pairs_per_task:
                    break
                c_msgs = list(c_row.get("messages") or [])
                r_msgs = list(r_row.get("messages") or [])
                if rewrite_minimal:
                    c_msgs = _rewrite_system_minimal(c_msgs, task, protocol)
                    r_msgs = _rewrite_system_minimal(r_msgs, task, protocol)
                if len(c_msgs) < 2 or len(r_msgs) < 2:
                    drops["short_messages"] += 1
                    continue
                if canonical_json(c_msgs[:2]) != canonical_json(r_msgs[:2]):
                    drops["prompt_prefix_mismatch"] += 1
                    continue
                if canonical_json(c_msgs) == canonical_json(r_msgs):
                    drops["identical_chosen_rejected"] += 1
                    continue
                ph = _sha256(tid + "\n" + canonical_json(c_msgs) + "\n" + canonical_json(r_msgs))
                if ph in seen_pair_hashes:
                    drops["duplicate_pair"] += 1
                    continue
                seen_pair_hashes.add(ph)
                pair = {
                    "pair_id": f"dpo-{tid}-{ph[:8]}",
                    "task_id": tid,
                    "seed": c_row.get("seed"),
                    "task_family": task.get("task_family"),
                    "template_group": task.get("template_group"),
                    "split": "train",
                    "source_policy": source_policy,
                    "defect_type": defect,
                    "prompt": c_msgs[:2],
                    "chosen": c_msgs[2:],
                    "rejected": r_msgs[2:],
                    "context_distilled": bool(rewrite_minimal),
                    "pair_hash": ph,
                }
                pairs.append(pair)
                defect_counts[defect] += 1
                family_counts[str(task.get("task_family"))] += 1
                made += 1

    report = {
        "source_policy": source_policy,
        "n_pairs": len(pairs),
        "n_tasks_paired": len({p["task_id"] for p in pairs}),
        "n_chosen_tasks": len({k[0] for k in chosen_by_key}),
        "n_rejected_tasks": len({k[0] for k in rejected_by_key}),
        "min_pairs_threshold": min_pairs,
        "trigger_dpo": len(pairs) >= min_pairs,
        "defect_counts": dict(sorted(defect_counts.items())),
        "family_counts": dict(sorted(family_counts.items())),
        "drops": dict(sorted(drops.items())),
    }
    return pairs, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passed", nargs="+", required=True, help="trajectories_passed.jsonl paths")
    parser.add_argument("--failed", nargs="+", required=True, help="trajectories_failed.jsonl paths")
    parser.add_argument("--tasks-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-pairs-per-task", type=int, default=2)
    parser.add_argument("--rewrite-minimal", action="store_true")
    parser.add_argument("--protocol", default="qwen3_xml")
    parser.add_argument("--source-policy", default="on_policy_sft", choices=["on_policy_sft", "off_policy_base"])
    parser.add_argument("--min-pairs", type=int, default=20)
    args = parser.parse_args(argv)

    passed_rows = [r for p in args.passed for r in _load_jsonl(Path(p))]
    failed_rows = [r for p in args.failed for r in _load_jsonl(Path(p))]
    task_map = _load_task_map([Path(p) for p in args.tasks_dirs])

    pairs, report = build_pairs(
        passed_rows,
        failed_rows,
        task_map,
        max_pairs_per_task=args.max_pairs_per_task,
        rewrite_minimal=args.rewrite_minimal,
        protocol=args.protocol,
        source_policy=args.source_policy,
        min_pairs=args.min_pairs,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dpo_pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in pairs),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "dpo_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"dpo_pairs={report['n_pairs']} tasks={report['n_tasks_paired']} "
        f"trigger_dpo={report['trigger_dpo']} (min={args.min_pairs}) defects={report['defect_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
