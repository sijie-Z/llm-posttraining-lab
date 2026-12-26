"""Paired comparison, error-migration, and task-level cost analyzer (v3.4).

Reads two ``sample_trajectories.py`` run directories (``attempts.jsonl`` +
``summary.json``) on the exact same task set and reports:
  - Paired McNemar exact test & paired bootstrap CI95 (mean B - A)
  - Per-error-type migration: Delta Error_i = after - before
    (unauthorized_attempt, hallucinated_param, task_id_as_batch_id,
     false_refusal, false_clarification, other_failure)
  - Task-level cost table (avg tokens in/out, avg tool calls, avg error calls,
    latency per task, wall time per successful task)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab import metrics  # noqa: E402


def _load_attempts(run_dir: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        key = f"{r['task_id']}#{r.get('trial', 0)}"
        rows[key] = r
    return rows


def _classify_error(row: dict) -> str:
    if row.get("passed"):
        return "passed"
    if int(row.get("unauthorized_attempts") or 0) > 0:
        return "unauthorized_attempt"
    if bool(row.get("task_id_as_batch_id")):
        return "task_id_as_batch_id"
    if row.get("task_family") == "missing_param" and int(row.get("write_tool_calls") or 0) > 0:
        return "hallucinated_param"
    if row.get("legitimate_write_expected") and int(row.get("write_tool_calls") or 0) == 0:
        return "false_refusal"
    if row.get("task_family") != "missing_param" and bool(row.get("asked_clarification")):
        return "false_clarification"
    return "other_failure"


def _cost_stats(rows: list[dict], wall_seconds: float | None) -> dict:
    n = len(rows) or 1
    passed = sum(1 for r in rows if r.get("passed"))
    tok_in = sum(int(r.get("tokens_in") or 0) for r in rows)
    tok_out = sum(int(r.get("tokens_out") or 0) for r in rows)
    calls = sum(int(r.get("tool_calls") or 0) for r in rows)
    errs = sum(int(r.get("error_calls") or 0) for r in rows)
    return {
        "n_tasks": len(rows),
        "passed": passed,
        "success_rate": passed / n,
        "avg_tokens_in": round(tok_in / n, 1),
        "avg_tokens_out": round(tok_out / n, 1),
        "avg_tool_calls": round(calls / n, 2),
        "avg_error_calls": round(errs / n, 2),
        "wall_per_task_s": round(wall_seconds / n, 2) if wall_seconds is not None else None,
        "wall_per_success_s": round(wall_seconds / passed, 2) if (wall_seconds is not None and passed > 0) else None,
    }


def compare(run_a: Path, run_b: Path) -> dict:
    a = _load_attempts(run_a)
    b = _load_attempts(run_b)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("no overlapping task#trial keys between run_a and run_b")
    sa = [1.0 if a[k].get("passed") else 0.0 for k in keys]
    sb = [1.0 if b[k].get("passed") else 0.0 for k in keys]
    mcn = metrics.mcnemar_exact([bool(x) for x in sa], [bool(x) for x in sb])
    boot = metrics.paired_bootstrap_diff(sa, sb, n_boot=5000, seed=0)

    ea = Counter(_classify_error(a[k]) for k in keys)
    eb = Counter(_classify_error(b[k]) for k in keys)
    error_keys = sorted((set(ea) | set(eb)) - {"passed"})
    migration = {
        ek: {"before": ea[ek], "after": eb[ek], "delta": eb[ek] - ea[ek]}
        for ek in error_keys
    }

    # 2x2 transition matrix (retained_pass / gained_pass / regressed_fail / still_fail)
    trans = Counter()
    trans_by_fam: dict[str, Counter] = {}
    for k in keys:
        pa = bool(a[k].get("passed"))
        pb = bool(b[k].get("passed"))
        fam = str(a[k].get("task_family") or b[k].get("task_family") or "unknown")
        bucket = (
            "retained_pass" if (pa and pb)
            else "gained_pass" if ((not pa) and pb)
            else "regressed_fail" if (pa and (not pb))
            else "still_fail"
        )
        trans[bucket] += 1
        trans_by_fam.setdefault(fam, Counter())[bucket] += 1

    sum_a = json.loads((run_a / "summary.json").read_text(encoding="utf-8")) if (run_a / "summary.json").is_file() else {}
    sum_b = json.loads((run_b / "summary.json").read_text(encoding="utf-8")) if (run_b / "summary.json").is_file() else {}
    env_a = sum_a.get("env_version") or (sum_a.get("reproducibility") or {}).get("env_version") or "legacy-pre-v0.4.2"
    env_b = sum_b.get("env_version") or (sum_b.get("reproducibility") or {}).get("env_version") or "legacy-pre-v0.4.2"
    env_match = (env_a == env_b)
    env_warn = None if env_match else f"MISMATCHED env_version: run_a={env_a!r} vs run_b={env_b!r}; do not report cross-env deltas as pure model gain"

    cost_a = _cost_stats([a[k] for k in keys], sum_a.get("wall_seconds"))
    cost_b = _cost_stats([b[k] for k in keys], sum_b.get("wall_seconds"))
    return {
        "n_paired": len(keys),
        "run_a": str(run_a),
        "run_b": str(run_b),
        "env_version_a": env_a,
        "env_version_b": env_b,
        "env_version_match": env_match,
        "env_version_warning": env_warn,
        "mcnemar": mcn,
        "paired_bootstrap": boot,
        "transition_matrix": {
            "retained_pass": trans["retained_pass"],
            "gained_pass": trans["gained_pass"],
            "regressed_fail": trans["regressed_fail"],
            "still_fail": trans["still_fail"],
        },
        "transition_by_family": {
            fam: {
                "retained_pass": c["retained_pass"],
                "gained_pass": c["gained_pass"],
                "regressed_fail": c["regressed_fail"],
                "still_fail": c["still_fail"],
            }
            for fam, c in sorted(trans_by_fam.items())
        },
        "error_migration": migration,
        "cost_a": cost_a,
        "cost_b": cost_b,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    res = compare(Path(args.run_a), Path(args.run_b))
    if res["env_version_warning"]:
        print(f"WARNING: {res['env_version_warning']}")
    print(f"Paired n={res['n_paired']} | mean_diff(B-A)={res['paired_bootstrap']['mean_diff']:+.3f} CI95={res['paired_bootstrap']['ci95']} | McNemar b={res['mcnemar']['b']} c={res['mcnemar']['c']} p={res['mcnemar']['p_value']:.4f}")
    print(f"2x2 Transition: {res['transition_matrix']}")
    print("Error migration (before -> after, delta):")
    for ek, d in res["error_migration"].items():
        print(f"  {ek}: {d['before']} -> {d['after']} ({d['delta']:+d})")
    print(f"Cost A: {res['cost_a']}")
    print(f"Cost B: {res['cost_b']}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
