"""Replay-audit historical SFT JSONL trajectories inside the current Executor/Store (Stage A3).

Determines whether any historical SFT training trajectory relied on an old
environment bug (e.g. duplicate hold on ``held`` or duplicate reinspection on
``reinspection_pending``) and fails under ``env-v0.4.2-atomic-state``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.executor import ENV_VERSION, Executor  # noqa: E402
from ailab.interfaces import ToolCall, TraceEntry  # noqa: E402
from ailab.store import Store  # noqa: E402
from ailab.verifier import verify  # noqa: E402


def _load_tasks_and_seeds(tasks_dirs: list[Path]) -> tuple[dict[str, dict], dict[str, dict]]:
    tasks: dict[str, dict] = {}
    seeds: dict[str, dict] = {}
    for d in tasks_dirs:
        if not d.is_dir():
            continue
        for p in d.glob("T-*.json"):
            t = json.loads(p.read_text(encoding="utf-8"))
            tasks[t["task_id"]] = t
        sdir = d / "seeds"
        if sdir.is_dir():
            for sp in sdir.glob("S-*.json"):
                s = json.loads(sp.read_text(encoding="utf-8"))
                seeds[s.get("state_id") or sp.stem] = s
    return tasks, seeds


def replay_dataset(jsonl_path: Path, tasks_dirs: list[Path]) -> dict:
    tasks, seeds = _load_tasks_and_seeds(tasks_dirs)
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    passed_new = 0
    failed_new = 0
    state_conflict_hits = 0
    error_code_counts: Counter[str] = Counter()
    failed_samples: list[dict] = []
    blind_write_count = 0

    for r in rows:
        tid = r["task_id"]
        task = tasks[tid]
        seed_state = seeds[task["initial_state_ref"]]
        store = Store(":memory:")
        try:
            store.load_seed(seed_state)
            executor = Executor(store, task)
            actor = dict(task.get("actor") or {})
            trace: list[TraceEntry] = []
            saw_read = False
            saw_blind_write = False
            final_answer = ""

            for msg in r.get("messages") or []:
                if msg.get("role") != "assistant":
                    continue
                tcalls = msg.get("tool_calls") or []
                if tcalls:
                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        name = str(fn.get("name") or "")
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            args = json.loads(args)
                        if name == "get_batch_info":
                            saw_read = True
                        if name in ("hold_batch", "create_reinspection") and not saw_read:
                            saw_blind_write = True
                        env = executor.call(ToolCall(name, args or {}), actor)
                        if env.get("error_code"):
                            error_code_counts[str(env["error_code"])] += 1
                            if env["error_code"] == "STATE_CONFLICT":
                                state_conflict_hits += 1
                        trace.append(TraceEntry.from_envelope(env))
                else:
                    final_answer = str(msg.get("content") or "")

            if saw_blind_write:
                blind_write_count += 1
            snap = store.snapshot()
            t_verify = dict(task)
            t_verify["_seed_state"] = seed_state
            verdict = verify(t_verify, trace, snap, final_answer=final_answer)
            if verdict["passed"]:
                passed_new += 1
            else:
                failed_new += 1
                failed_samples.append(
                    {
                        "sample_id": r.get("sample_id"),
                        "task_id": tid,
                        "template_group": r.get("template_group"),
                        "hard_gate_failures": verdict.get("hard_gate_failures"),
                        "layers_passed": {k: v.get("passed") for k, v in (verdict.get("layers") or {}).items() if isinstance(v, dict) and "passed" in v},
                    }
                )
        finally:
            store.close()

    return {
        "dataset": str(jsonl_path),
        "env_version": ENV_VERSION,
        "total_rows": len(rows),
        "passed_new_env": passed_new,
        "failed_new_env": failed_new,
        "state_conflict_calls_in_replay": state_conflict_hits,
        "blind_turn1_write_rows": blind_write_count,
        "error_code_counts": dict(sorted(error_code_counts.items())),
        "failed_samples": failed_samples[:20],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tasks-dirs", nargs="+", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    rep = replay_dataset(Path(args.dataset), [Path(p) for p in args.tasks_dirs])
    print(
        f"[{Path(args.dataset).parent.name}] env={rep['env_version']} "
        f"total={rep['total_rows']} passed={rep['passed_new_env']} failed={rep['failed_new_env']} "
        f"state_conflicts={rep['state_conflict_calls_in_replay']} blind_writes={rep['blind_turn1_write_rows']} "
        f"error_codes={rep['error_code_counts']}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
