"""Validate sampled trajectories against the Canonical Trace Schema.

This is the independent Trace Validator: it sits between the sampler/executor
and the SFT builder.  It upgrades legacy ``messages`` trajectories, checks
call-id pairing and event order, recomputes the trace hash, and verifies that
the task metadata/split matches the manifest.

Example:
    python scripts/validate_traces.py \
        --trajectories ../Data/batch3_sampling/train-9b/trajectories_passed.jsonl \
        --manifest tasks/v0.4/manifest.json --out trace_validation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.trace_schema import (  # noqa: E402
    TraceValidationError,
    canonicalize_trace,
    trace_hash,
)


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


def validate_records(rows: list[dict], entries: dict[str, dict]) -> dict:
    errors: list[dict] = []
    split_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    traces = 0
    for index, row in enumerate(rows, start=1):
        task_id = str(row.get("task_id") or f"row#{index}")
        original_hash = row.get("trace_hash")
        try:
            trace = canonicalize_trace(row)
        except TraceValidationError as exc:
            errors.append({"row": index, "task_id": task_id, "errors": exc.errors})
            continue
        traces += 1
        split_counts[str(trace.get("split"))] += 1
        for event in trace.get("events", []):
            event_counts[str(event.get("type"))] += 1
        entry = entries.get(task_id)
        if entry is None:
            errors.append({"row": index, "task_id": task_id, "errors": ["task not in manifest"]})
            continue
        if not trace.get("split"):
            errors.append({"row": index, "task_id": task_id, "errors": ["split is required"]})
        elif trace["split"] != entry.get("split"):
            errors.append(
                {
                    "row": index,
                    "task_id": task_id,
                    "errors": [f"split {trace['split']!r} != manifest {entry.get('split')!r}"],
                }
            )
        if not trace.get("template_group"):
            errors.append({"row": index, "task_id": task_id, "errors": ["template_group is required"]})
        elif trace["template_group"] != entry.get("template_group"):
            errors.append(
                {"row": index, "task_id": task_id, "errors": ["template_group mismatch"]}
            )
        recomputed = trace_hash(trace)
        if original_hash and original_hash != recomputed:
            errors.append(
                {
                    "row": index,
                    "task_id": task_id,
                    "errors": ["trace_hash does not match recomputed hash"],
                }
            )
    return {
        "n_rows": len(rows),
        "n_valid": traces,
        "n_errors": len(errors),
        "splits": dict(sorted(split_counts.items())),
        "events": dict(sorted(event_counts.items())),
        "errors": errors[:200],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--manifest", default=str(ROOT / "tasks" / "v0.4" / "manifest.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = {entry["task_id"]: entry for entry in manifest.get("tasks", [])}

    rows = load_jsonl(Path(args.trajectories))
    report = validate_records(rows, entries)
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"traces={report['n_valid']}/{report['n_rows']} errors={report['n_errors']} "
        f"events={report['events']}"
    )
    for error in report["errors"][:20]:
        print("ERROR", error["task_id"], "; ".join(error["errors"]))
    return 1 if report["n_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
