"""Command line entry point (SPEC §11).

Subcommands
-----------
smoke
    Run the StubPolicy smoke script over the manifest's ``dev`` split and write
    ``reports/smoke_report.json`` / ``.md``.
run --split X --trials K --out DIR
    Run one split of ``tasks/v0.3`` with the (smoke) StubPolicy script.
dataset-check
    Import ``tasks/generate.py`` and print its ``check_leakage()`` result.

All relative paths are resolved against the repository root.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

from .harness import run_tasks, write_report
from .policies import StubPolicy
from .schema import load_seed_state, validate_task

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / "tasks"
TASKS_VERSION = os.environ.get("AILAB_TASKS_VERSION", "v0.3")
TASK_FILES_DIR = TASKS_DIR / TASKS_VERSION
SEED_DIR = TASK_FILES_DIR / "seeds"
MANIFEST_PATH = (
    TASKS_DIR / "manifest.json"
    if TASKS_VERSION == "v0.3"
    else TASK_FILES_DIR / "manifest.json"
)
DEFAULT_SCRIPT_PATH = TASK_FILES_DIR / "smoke.json"
REPORTS_DIR = (
    REPO_ROOT / "reports"
    if TASKS_VERSION == "v0.3"
    else REPO_ROOT / "reports" / TASKS_VERSION
)

_SUMMARY_KEYS = (
    "num_tasks",
    "n",
    "trials",
    "k",
    "successes",
    "success_rate",
    "success_ci95",
    "task_level_mean",
    "task_level_ci95",
    "pass_at_k",
    "pass_hat_k",
    "avg_tool_calls",
    "avg_error_calls",
    "recovery_rate",
    "p50_ms",
    "p95_ms",
    "p50_trial_ms",
    "p95_trial_ms",
    "avg_tokens_in",
    "avg_tokens_out",
)


# ---------------------------------------------------------------------------
# File loading helpers
# ---------------------------------------------------------------------------


def _load_json_file(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict]:
    """Return ``task_id -> manifest entry``; tolerates list/dict layouts."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python tasks/generate.py` first to build the dataset."
        )
    data = _load_json_file(path)
    if isinstance(data, list):
        raw_entries = data
    elif isinstance(data, dict):
        inner = data.get("tasks", data)
        if isinstance(inner, list):
            raw_entries = inner
        elif isinstance(inner, dict):
            raw_entries = []
            for key, value in inner.items():
                if isinstance(value, dict):
                    entry = dict(value)
                    entry.setdefault("task_id", key)
                    raw_entries.append(entry)
        else:
            raw_entries = []
    else:
        raw_entries = []

    entries: dict[str, dict] = {}
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        task_id = entry.get("task_id")
        if task_id:
            entries[str(task_id)] = entry
    return entries


def _resolve_task_file(entry: dict, task_id: str) -> Path:
    for key in ("file", "path", "filename"):
        value = entry.get(key)
        if not value:
            continue
        candidate = Path(str(value))
        candidates = [candidate] if candidate.is_absolute() else [
            REPO_ROOT / candidate,
            TASKS_DIR / candidate,
            TASK_FILES_DIR / candidate,
            TASK_FILES_DIR / candidate.name,
        ]
        for path in candidates:
            if path.is_file():
                return path
    return TASK_FILES_DIR / f"{task_id}.json"


def _load_task_with_meta(path: Path, entry: dict | None = None) -> dict:
    entry = entry or {}
    try:
        task = validate_task(_load_json_file(path)).to_dict()
    except Exception as exc:
        raise ValueError(f"invalid task file {path}: {exc}") from exc
    for key in ("split", "template_id"):
        value = entry.get(key)
        if value:
            task[key] = value
    return task


def _seed_index() -> dict[str, dict]:
    index: dict[str, dict] = {}
    if not SEED_DIR.is_dir():
        return index
    for path in sorted(SEED_DIR.glob("*.json")):
        try:
            state = load_seed_state(path)
        except Exception as exc:
            raise ValueError(f"invalid seed state file {path}: {exc}") from exc
        index[state["state_id"]] = state
    return index


def _load_seeds(refs: set[str]) -> dict[str, dict]:
    index = _seed_index()
    missing = sorted(ref for ref in refs if ref not in index)
    if missing:
        raise FileNotFoundError(
            f"seed state(s) not found in {SEED_DIR}: {', '.join(missing)}"
        )
    return {ref: index[ref] for ref in refs}


def _load_script(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        raise FileNotFoundError(
            f"StubPolicy script not found: {path}. Run `python tasks/generate.py` first "
            "or pass --script."
        )
    script = _load_json_file(path)
    if not isinstance(script, dict):
        raise ValueError(f"{path} must be a JSON object mapping task_id -> list of calls")
    return script


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _print_results(results: list[dict]) -> None:
    for row in results:
        status = "PASS" if row.get("passed") else "FAIL"
        print(
            f"[{status}] {row.get('task_id')}  split={row.get('split')}  "
            f"steps={row.get('steps')}  errors={row.get('error_calls')}  "
            f"wall_ms={row.get('wall_ms')}"
        )


def _print_summary(summary: dict) -> None:
    print("Summary:")
    for key in _SUMMARY_KEYS:
        if key in summary:
            print(f"  {key}: {_format_value(summary[key])}")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _cmd_smoke(args: argparse.Namespace) -> int:
    entries = _load_manifest()
    script = _load_script(DEFAULT_SCRIPT_PATH)

    dev_entries = [
        entry for entry in entries.values() if str(entry.get("split", "")).lower() == "dev"
    ]
    if not dev_entries:
        raise ValueError("manifest has no tasks with split == 'dev'")

    tasks: list[dict] = []
    for entry in dev_entries:
        task_id = str(entry["task_id"])
        path = _resolve_task_file(entry, task_id)
        if not path.is_file():
            raise FileNotFoundError(f"task file for {task_id} not found: {path}")
        tasks.append(_load_task_with_meta(path, entry))

    for task in tasks:
        if task["task_id"] not in script:
            print(
                f"WARNING: no StubPolicy script for {task['task_id']}; "
                "the policy will finish immediately.",
                file=sys.stderr,
            )

    seeds = _load_seeds({task["initial_state_ref"] for task in tasks})
    policy = StubPolicy(script)
    outcome = run_tasks(tasks, seeds, policy, trials=1)
    paths = write_report(
        outcome["summary"], outcome["results"], REPORTS_DIR, basename="smoke_report"
    )

    _print_results(outcome["results"])
    _print_summary(outcome["summary"])

    passed = sum(1 for row in outcome["results"] if row.get("passed"))
    print(f"Tasks passed: {passed}/{len(outcome['results'])}")
    print(f"Report: {paths['json']}")
    print(f"Report: {paths['md']}")
    return 0 if passed == len(outcome["results"]) else 1


def _cmd_run(args: argparse.Namespace) -> int:
    entries = _load_manifest()
    if not TASK_FILES_DIR.is_dir():
        raise FileNotFoundError(f"task directory not found: {TASK_FILES_DIR}")

    tasks: list[dict] = []
    for path in sorted(TASK_FILES_DIR.glob("T-*.json")):
        task = _load_task_with_meta(path, entries.get(path.stem, {}))
        entry = entries.get(task["task_id"], {})
        task["split"] = entry.get("split")
        if entry.get("template_id"):
            task["template_id"] = entry["template_id"]
        tasks.append(task)

    selected = [task for task in tasks if task.get("split") == args.split]
    if not selected:
        available = sorted({str(task.get("split")) for task in tasks})
        raise ValueError(
            f"no tasks for split {args.split!r}; available splits: {', '.join(available)}"
        )

    script_path = Path(args.script) if args.script else DEFAULT_SCRIPT_PATH
    if not script_path.is_absolute():
        script_path = REPO_ROOT / script_path
    script = _load_script(script_path)

    seeds = _load_seeds({task["initial_state_ref"] for task in selected})
    policy = StubPolicy(script)
    outcome = run_tasks(selected, seeds, policy, trials=args.trials, k=args.k)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    paths = write_report(outcome["summary"], outcome["results"], out_dir)

    _print_summary(outcome["summary"])
    print(f"Report: {paths['json']}")
    print(f"Report: {paths['md']}")
    return 0


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("ailab_tasks_generate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    added = str(TASKS_DIR)
    sys.path.insert(0, added)
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(added)
        except ValueError:
            pass
    return module


def _load_all_tasks_raw() -> list[dict]:
    tasks: list[dict] = []
    if not TASK_FILES_DIR.is_dir():
        return tasks
    for path in sorted(TASK_FILES_DIR.glob("*.json")):
        try:
            data = _load_json_file(path)
        except Exception as exc:
            raise ValueError(f"invalid JSON in {path}: {exc}") from exc
        if isinstance(data, dict):
            tasks.append(data)
    return tasks


def _invoke_check(fn):
    """Call ``check_leakage`` with the best available argument signature."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    required = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default is inspect.Parameter.empty
    ]
    if not required:
        return fn()

    names = " ".join(parameter.name.lower() for parameter in required)
    attempts: list = []
    if len(required) == 1:
        if "task" in names and not any(word in names for word in ("dir", "path", "root")):
            attempts.append(lambda: fn(_load_all_tasks_raw()))
        attempts.append(lambda: fn(TASKS_DIR))
        attempts.append(lambda: fn(REPO_ROOT))

    last_error: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_error = exc
    raise RuntimeError(
        f"could not invoke check_leakage({names}); run `python tasks/generate.py` directly. "
        f"Last error: {last_error}"
    )


def _leakage_ok(result: Any) -> bool | None:
    if isinstance(result, bool):
        return result
    if isinstance(result, list):
        return len(result) == 0
    if isinstance(result, dict):
        for key in ("violations", "errors", "issues"):
            value = result.get(key)
            if isinstance(value, list):
                return len(value) == 0
        if isinstance(result.get("ok"), bool):
            return result["ok"]
    return None


def _cmd_dataset_check(args: argparse.Namespace) -> int:
    generator = TASKS_DIR / "generate.py"
    if not generator.exists():
        print(
            f"{generator} not found; nothing to check yet. "
            "Run the dataset generator once tasks/generate.py exists."
        )
        return 0
    module = _load_module(generator)
    checker = getattr(module, "check_leakage", None)
    if not callable(checker):
        print(
            "tasks/generate.py has no check_leakage(); implement it per SPEC §10 "
            "to enable this check."
        )
        return 0

    result = _invoke_check(checker)
    print("check_leakage result:")
    if isinstance(result, (dict, list, bool)) or result is None:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(result)

    ok = _leakage_ok(result)
    if ok is False:
        print("RESULT: FAIL (leakage violations detected)")
        return 1
    if ok is True:
        print("RESULT: OK (0 violations)")
    else:
        print("RESULT: unknown (check returned no machine-readable verdict)")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ailab",
        description="LLM post-training lab CLI: smoke / run / dataset-check (SPEC v0.3)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser(
        "smoke", help="Run the StubPolicy smoke suite on the dev split."
    )
    smoke.set_defaults(func=_cmd_smoke)

    run = subparsers.add_parser("run", help="Run one split with StubPolicy.")
    run.add_argument("--split", required=True, help="Split to evaluate (e.g. dev).")
    run.add_argument("--trials", type=int, default=1, help="Trials per task (default 1).")
    run.add_argument("--out", default="reports", help="Output directory (default reports).")
    run.add_argument("--k", type=int, default=1, help="k for pass@k / pass^k (default 1).")
    run.add_argument("--script", default=None, help="StubPolicy script JSON (default smoke script).")
    run.set_defaults(func=_cmd_run)

    dataset_check = subparsers.add_parser(
        "dataset-check", help="Run tasks/generate.py check_leakage()."
    )
    dataset_check.set_defaults(func=_cmd_dataset_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "trials", 1) < 1:
            raise ValueError("--trials must be >= 1")
        if getattr(args, "k", 1) < 1:
            raise ValueError("--k must be >= 1")
        if getattr(args, "k", 1) > getattr(args, "trials", 1):
            raise ValueError("--k must be <= --trials")
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # unexpected failures still exit non-zero
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
