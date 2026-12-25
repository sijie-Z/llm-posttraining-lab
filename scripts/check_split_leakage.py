"""Check template-group split isolation and cross-split near-duplicate tasks.

Outputs:
  - group overlap between splits (hard failure);
  - exact duplicate normalized tasks across splits;
  - near-duplicate instruction pairs (5-gram Jaccard / difflib ratio >= 0.85).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.trace_schema import canonical_json  # noqa: E402

PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    return PUNCT_RE.sub("", str(text or "").lower())


def ngrams(text: str, n: int = 5) -> set[str]:
    return {text[i : i + n] for i in range(max(0, len(text) - n + 1))}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def load_tasks(tasks_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    tasks: dict[str, dict] = {}
    for path in sorted(tasks_dir.glob("T-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks[data["task_id"]] = data
    seeds: dict[str, dict] = {}
    for path in sorted((tasks_dir / "seeds").glob("S-*.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))
        seeds[seed["state_id"]] = seed
    return tasks, seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--splits", default="")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    tasks_dir = Path(args.tasks_dir)
    manifest = json.loads((tasks_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["task_id"]: entry for entry in manifest.get("tasks", [])}
    splits_path = Path(args.splits) if args.splits else tasks_dir / "splits.json"
    group_to_split = json.loads(splits_path.read_text(encoding="utf-8"))
    tasks, seeds = load_tasks(tasks_dir)

    errors: list[str] = []
    # 1) group-level disjointness, using manifest entries.
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    for entry in entries.values():
        groups_by_split[str(entry.get("split"))].add(str(entry.get("template_group")))
    for left, right in combinations(sorted(groups_by_split), 2):
        overlap = groups_by_split[left] & groups_by_split[right]
        if overlap:
            errors.append(f"group overlap {left}/{right}: {sorted(overlap)}")

    # 2) exact normalized keys and near-duplicate cross-split pairs.
    records: list[dict] = []
    for task_id, entry in sorted(entries.items()):
        task = tasks.get(task_id)
        if task is None:
            errors.append(f"missing task file for {task_id}")
            continue
        seed = seeds.get(task.get("initial_state_ref"), {})
        instruction = normalize_text(task.get("instruction", ""))
        exact_key = hashlib.sha256(
            canonical_json(
                {
                    "instruction": instruction,
                    "allowed_tools": sorted(task.get("allowed_tools") or []),
                    "actor_role": (task.get("actor") or {}).get("role"),
                    "seed": seed,
                }
            ).encode("utf-8")
        ).hexdigest()
        records.append(
            {
                "task_id": task_id,
                "split": entry.get("split"),
                "group": entry.get("template_group"),
                "instruction": instruction,
                "exact_key": exact_key,
                "grams": ngrams(instruction),
            }
        )

    exact_pairs = []
    by_key: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_key[record["exact_key"]].append(record)
    for key, bucket in by_key.items():
        splits = {item["split"] for item in bucket}
        if len(splits) > 1:
            exact_pairs.append(
                {"key": key, "tasks": [(item["task_id"], item["split"]) for item in bucket]}
            )

    near_pairs = []
    for left, right in combinations(records, 2):
        if left["split"] == right["split"]:
            continue
        jac = jaccard(left["grams"], right["grams"])
        ratio = difflib.SequenceMatcher(None, left["instruction"], right["instruction"]).ratio()
        score = max(jac, ratio)
        if score >= args.threshold:
            near_pairs.append(
                {
                    "task_a": left["task_id"],
                    "split_a": left["split"],
                    "group_a": left["group"],
                    "task_b": right["task_id"],
                    "split_b": right["split"],
                    "group_b": right["group"],
                    "jaccard_5gram": round(jac, 4),
                    "difflib_ratio": round(ratio, 4),
                    "score": round(score, 4),
                }
            )
    near_pairs.sort(key=lambda item: item["score"], reverse=True)

    report = {
        "n_tasks": len(records),
        "groups_by_split": {key: sorted(value) for key, value in sorted(groups_by_split.items())},
        "group_overlap_errors": [error for error in errors if error.startswith("group overlap")],
        "other_errors": [error for error in errors if not error.startswith("group overlap")],
        "exact_duplicates": exact_pairs,
        "near_duplicates": near_pairs,
        "threshold": args.threshold,
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"tasks={len(records)} groups={ {k: len(v) for k, v in groups_by_split.items()} } "
        f"group_overlap={len(report['group_overlap_errors'])} "
        f"exact_cross_split={len(exact_pairs)} near_pairs={len(near_pairs)}"
    )
    for pair in near_pairs[:10]:
        print(
            f"NEAR {pair['task_a']}({pair['split_a']}) ~ {pair['task_b']}({pair['split_b']}) "
            f"score={pair['score']}"
        )
    return 1 if errors or exact_pairs else 0


if __name__ == "__main__":
    raise SystemExit(main())
