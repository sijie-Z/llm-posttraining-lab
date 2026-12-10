"""Evaluate a private hidden task set without publishing it.

The private v0.3 tasks, seeds and reference scripts live outside the repository
(by default ``Data/private_hidden_test``).  This script loads that directory,
runs the deterministic StubPolicy reference scripts through the real harness,
and writes a report into the private directory.

Usage:
    python scripts/private_eval.py
    python scripts/private_eval.py --root "D:/.../Data/private_hidden_test" --trials 1
    python scripts/private_eval.py --root "../Data/batch3_private" \
        --manifest tasks/v0.4/private_manifest.sha256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.harness import run_tasks, write_report  # noqa: E402
from ailab.policies import StubPolicy  # noqa: E402
from ailab.schema import load_seed_state, validate_task  # noqa: E402

DEFAULT_ROOT = ROOT.parent / "Data" / "private_hidden_test"
DEFAULT_MANIFEST = ROOT / "tasks" / "private_manifest.sha256"


def verify_manifest(root: pathlib.Path, manifest_path: pathlib.Path) -> None:
    """Verify the public hash commitment against the private files."""
    if not manifest_path.is_file():
        print(f"hash commitment not found, skipping: {manifest_path}")
        return
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, relative = line.partition("  ")
        if not digest or not relative:
            raise ValueError(f"bad hash line in {manifest_path}: {line!r}")
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"private file missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"hash mismatch for {relative}: {actual} != {digest}")
        checked += 1
    print(f"hash commitment verified: {checked} files")


def load_private(root: pathlib.Path) -> tuple[list[dict], dict[str, dict], dict]:
    tasks_dir = root / "tasks"
    seeds_dir = root / "seeds"
    script_path = root / "smoke.json"
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"private task directory not found: {tasks_dir}")
    if not seeds_dir.is_dir():
        raise FileNotFoundError(f"private seed directory not found: {seeds_dir}")
    if not script_path.is_file():
        raise FileNotFoundError(f"private smoke script not found: {script_path}")

    tasks: list[dict] = []
    for path in sorted(tasks_dir.glob("T-*.json")):
        task = validate_task(json.loads(path.read_text(encoding="utf-8"))).to_dict()
        task["split"] = "hidden_test"
        tasks.append(task)
    if not tasks:
        raise ValueError(f"no private tasks found in {tasks_dir}")

    seeds: dict[str, dict] = {}
    for path in sorted(seeds_dir.glob("S-*.json")):
        state = load_seed_state(path)
        seeds[state["state_id"]] = state
    script = json.loads(script_path.read_text(encoding="utf-8"))
    return tasks, seeds, script


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="private dataset root")
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="public SHA-256 commitment for the private files",
    )
    parser.add_argument("--trials", type=int, default=1, help="trials per task")
    parser.add_argument("--k", type=int, default=1, help="k for pass@k / pass^k")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root)
    verify_manifest(root, pathlib.Path(args.manifest))
    tasks, seeds, script = load_private(root)
    missing = sorted(
        task["initial_state_ref"] for task in tasks if task["initial_state_ref"] not in seeds
    )
    if missing:
        raise ValueError(f"private tasks reference missing seeds: {sorted(set(missing))}")

    policy = StubPolicy(script)
    outcome = run_tasks(tasks, seeds, policy, trials=args.trials, k=args.k)
    out_dir = root / "reports"
    paths = write_report(
        outcome["summary"], outcome["results"], out_dir, basename="private_smoke"
    )

    passed = sum(1 for row in outcome["results"] if row.get("passed"))
    print(f"private tasks: {passed}/{len(outcome['results'])} passed")
    print(f"report: {paths['json']}")
    print(f"report: {paths['md']}")
    return 0 if passed == len(outcome["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
