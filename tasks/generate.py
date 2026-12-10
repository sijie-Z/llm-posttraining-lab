"""Deterministic split assignment, manifest generation and leakage checks (v0.3).

Run from the repository root:

    python tasks/generate.py

The manifest is rebuilt from ``tasks/v0.3/*.json``.  Any schema, seed-reference,
smoke-fixture or leakage problem is reported and causes a non-zero exit.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ailab import interfaces, schema  # noqa: E402

TASKS_VERSION = os.environ.get("AILAB_TASKS_VERSION", "v0.3")
_REVISION_BY_VERSION = {"v0.3": "v0.3.0", "v0.4": "v0.4.0"}
if TASKS_VERSION not in _REVISION_BY_VERSION:
    raise SystemExit(
        f"AILAB_TASKS_VERSION must be one of {sorted(_REVISION_BY_VERSION)}; "
        f"got {TASKS_VERSION!r}"
    )
DATASET_REVISION = _REVISION_BY_VERSION[TASKS_VERSION]
TASKS_DIR = ROOT / "tasks" / TASKS_VERSION
SEEDS_DIR = TASKS_DIR / "seeds"
SMOKE_PATH = TASKS_DIR / "smoke.json"
SPLIT_MAP_PATH = TASKS_DIR / "splits.json"
MANIFEST_PATH = (
    ROOT / "tasks" / "manifest.json"
    if TASKS_VERSION == "v0.3"
    else TASKS_DIR / "manifest.json"
)
SPLITS = ("train", "dev", "validation", "generalization")
MUTATING_TOOLS = ("create_reinspection", "hold_batch")

_SPLIT_OVERRIDES: dict[str, str] | None = None


def load_split_overrides() -> dict[str, str]:
    """Load the explicit template -> split map (v0.3)."""
    global _SPLIT_OVERRIDES
    if _SPLIT_OVERRIDES is None:
        if SPLIT_MAP_PATH.is_file():
            data = json.loads(SPLIT_MAP_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise schema.SchemaError(f"{SPLIT_MAP_PATH} must contain an object")
            _SPLIT_OVERRIDES = {str(key): str(value) for key, value in data.items()}
        else:
            _SPLIT_OVERRIDES = {}
    return _SPLIT_OVERRIDES


def compute_split(template_id: str) -> str:
    """Explicit v0.3 split map; fallback to the historical hash split.

    The v0.3 map is authoritative for every published template. The fallback
    keeps the function usable while migrating and never returns the private
    ``hidden_test`` split.
    """
    overrides = load_split_overrides()
    if template_id in overrides:
        return overrides[template_id]
    bucket = int(hashlib.sha256(template_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 35:
        return "dev"
    if bucket < 85:
        return "validation"
    return "generalization"


def _task_paths() -> list[Path]:
    return sorted(TASKS_DIR.glob("T-*.json"), key=lambda path: path.name)


def load_tasks() -> list[dict]:
    """Load and schema-validate every task file, sorted by ``task_id``."""
    tasks: list[dict] = []
    seen: set[str] = set()
    for path in _task_paths():
        data = schema.load_json(path)
        task = schema.load_task(path)
        if path.stem != task.task_id:
            raise schema.SchemaError(
                f"{path.name}: file name must match task_id '{task.task_id}'"
            )
        if task.task_id in seen:
            raise schema.SchemaError(f"duplicate task_id: {task.task_id}")
        seen.add(task.task_id)
        tasks.append(data)
    if not tasks:
        raise schema.SchemaError(f"no task files found in {TASKS_DIR}")
    tasks.sort(key=lambda item: item["task_id"])
    return tasks


def load_seed_states() -> dict[str, dict]:
    """Load every seed state, keyed by ``state_id``."""
    seeds: dict[str, dict] = {}
    for path in sorted(SEEDS_DIR.glob("S-*.json"), key=lambda item: item.name):
        data = schema.load_seed_state(path)
        state_id = data["state_id"]
        if path.stem != state_id:
            raise schema.SchemaError(
                f"{path.name}: file name must match state_id '{state_id}'"
            )
        if state_id in seeds:
            raise schema.SchemaError(f"duplicate state_id: {state_id}")
        seeds[state_id] = data
    if not seeds:
        raise schema.SchemaError(f"no seed states found in {SEEDS_DIR}")
    return seeds


def build_manifest(tasks: list[dict] | None = None) -> dict:
    """Build the deterministic manifest, sorted by ``task_id``.

    Each entry records the task id, split, template id, sha256 of the task file
    bytes and the task family.
    """
    if tasks is None:
        tasks = load_tasks()
    entries: list[dict] = []
    for data in sorted(tasks, key=lambda item: item["task_id"]):
        task_id = data["task_id"]
        path = TASKS_DIR / f"{task_id}.json"
        if not path.is_file():
            raise schema.SchemaError(f"task file not found for {task_id}: {path}")
        group = data.get("template_group") or data["template_id"]
        entry = {
            "task_id": task_id,
            "split": compute_split(group),
            "template_id": data["template_id"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "task_family": data["task_family"],
        }
        if data.get("template_group"):
            entry["template_group"] = group
        entries.append(entry)
    return {"dataset_revision": DATASET_REVISION, "tasks": entries}


def check_leakage(
    tasks: list[dict] | None = None, manifest: dict | None = None
) -> list[str]:
    """Return leakage violations (empty list means clean).

    Checks:
      * duplicate task ids;
      * duplicate ``(instruction, initial_state_ref)`` pairs;
      * a template id spanning more than one split;
      * manifest entries whose split disagrees with ``compute_split``;
      * manifest/task set mismatches.
    """
    if tasks is None:
        tasks = load_tasks()
    violations: list[str] = []

    id_counts = Counter(data["task_id"] for data in tasks)
    for task_id, count in sorted(id_counts.items()):
        if count > 1:
            violations.append(f"duplicate task_id: {task_id} appears {count} times")

    pair_counts = Counter(
        (data["instruction"], data["initial_state_ref"]) for data in tasks
    )
    for (instruction, state_ref), count in sorted(pair_counts.items()):
        if count > 1:
            preview = instruction if len(instruction) <= 40 else instruction[:40] + "..."
            violations.append(
                "duplicate (instruction, initial_state_ref) "
                f"x{count} for {state_ref}: {preview}"
            )

    if manifest is None:
        entries = [
            {
                "task_id": data["task_id"],
                "template_id": data["template_id"],
                "template_group": data.get("template_group")
                or data["template_id"],
                "split": compute_split(
                    data.get("template_group") or data["template_id"]
                ),
            }
            for data in tasks
        ]
    else:
        entries = manifest.get("tasks", []) if isinstance(manifest, dict) else list(manifest)
    known_ids = {data["task_id"] for data in tasks}
    manifest_ids = {entry.get("task_id") for entry in entries}
    for task_id in sorted(known_ids - manifest_ids):
        violations.append(f"task missing from manifest: {task_id}")
    for task_id in sorted(manifest_ids - known_ids):
        violations.append(f"manifest entry without task file: {task_id}")

    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        task_id = entry.get("task_id")
        group = entry.get("template_group") or entry.get("template_id")
        split = entry.get("split")
        if split not in SPLITS:
            violations.append(f"task {task_id}: invalid split '{split}'")
            continue
        if group:
            splits_by_group[group].add(split)
            expected = compute_split(group)
            if split != expected:
                violations.append(
                    f"task {task_id}: split '{split}' != compute_split('{group}') = '{expected}'"
                )
    for group, splits in sorted(splits_by_group.items()):
        if len(splits) > 1:
            violations.append(
                f"template_group '{group}' spans splits: {sorted(splits)}"
            )
    return violations


def validate_seed_references(tasks: list[dict], seeds: dict[str, dict]) -> list[str]:
    """Validate seed references, invariant batch ids and fault-tool exposure."""
    problems: list[str] = []
    for data in tasks:
        task_id = data["task_id"]
        state_ref = data["initial_state_ref"]
        seed = seeds.get(state_ref)
        if seed is None:
            problems.append(f"{task_id}: initial_state_ref '{state_ref}' has no seed state")
            continue
        batches = {batch["id"]: batch for batch in seed["batches"]}
        for invariant in data["required_invariants"]:
            batch_id = invariant.get("batch_id")
            if batch_id is None:
                continue
            if batch_id not in batches:
                problems.append(
                    f"{task_id}: invariant references batch '{batch_id}' "
                    f"not present in seed '{state_ref}'"
                )
                continue
            if invariant["type"] == "field_unchanged":
                field = invariant["field"]
                if field not in batches[batch_id]:
                    problems.append(
                        f"{task_id}: field_unchanged references missing field "
                        f"'{field}' on batch '{batch_id}'"
                    )
        allowed = set(data["allowed_tools"])
        for fault in data.get("fault_injection", []):
            if fault["tool"] not in allowed:
                problems.append(
                    f"{task_id}: fault tool '{fault['tool']}' is not in allowed_tools"
                )
    return problems


def validate_smoke(tasks: list[dict], smoke_path: Path = SMOKE_PATH) -> list[str]:
    """Validate smoke coverage, allowed tools and tool arguments."""
    problems: list[str] = []
    if not smoke_path.is_file():
        return [f"smoke file not found: {smoke_path}"]
    smoke = schema.load_json(smoke_path)
    if not isinstance(smoke, dict):
        return [f"smoke file must contain an object: {smoke_path}"]

    by_id = {data["task_id"]: data for data in tasks}
    for task_id in sorted(set(by_id) - set(smoke)):
        problems.append(f"smoke script missing for task {task_id}")
    for task_id in sorted(set(smoke) - set(by_id)):
        problems.append(f"smoke script has unknown task id {task_id}")

    for task_id in sorted(set(by_id) & set(smoke)):
        script = smoke[task_id]
        allowed = set(by_id[task_id]["allowed_tools"])
        if not isinstance(script, list):
            problems.append(f"{task_id}: smoke script must be a list")
            continue
        answers = 0
        for index, call in enumerate(script):
            where = f"{task_id}: smoke call #{index + 1}"
            if not isinstance(call, dict):
                problems.append(f"{where} must be an object")
                continue
            if "answer" in call:
                answer = call.get("answer")
                if not isinstance(answer, str) or not answer.strip():
                    problems.append(f"{where}: answer must be a non-empty string")
                if index != len(script) - 1:
                    problems.append(f"{where}: answer must be the last entry")
                answers += 1
                continue
            tool = call.get("tool")
            args = call.get("args")
            if tool not in schema.TOOL_NAMES:
                problems.append(f"{where} uses unknown tool '{tool}'")
                continue
            if tool not in allowed:
                problems.append(f"{where} uses tool '{tool}' outside allowed_tools")
            if not isinstance(args, dict):
                problems.append(f"{where} args must be an object")
                continue
            try:
                interfaces.validate_tool_args(tool, args)
            except interfaces.ToolError as exc:
                problems.append(f"{where} has invalid args: {exc.code} {exc.message}")
        if answers == 0:
            problems.append(f"{task_id}: smoke script must end with a final answer")
    return problems


def validate_split_map(tasks: list[dict]) -> list[str]:
    """Require every template group to have an explicit, valid split."""
    problems: list[str] = []
    try:
        overrides = load_split_overrides()
    except (OSError, json.JSONDecodeError, schema.SchemaError) as exc:
        return [f"cannot load split map {SPLIT_MAP_PATH}: {exc}"]
    groups = {
        str(task.get("template_group") or task["template_id"]) for task in tasks
    }
    missing = sorted(groups - set(overrides))
    if missing:
        problems.append(f"split map missing template group(s): {', '.join(missing)}")
    for group, split in sorted(overrides.items()):
        if split not in SPLITS:
            problems.append(
                f"split map template group '{group}' has invalid split '{split}'"
            )
    extra = sorted(set(overrides) - groups)
    if extra:
        problems.append(f"split map has unused template group(s): {', '.join(extra)}")
    return problems


def check_manifest_structure(manifest: dict) -> list[str]:
    """Structural checks for CI: task ids, splits and family coverage."""
    problems: list[str] = []
    entries = manifest.get("tasks", []) if isinstance(manifest, dict) else []
    ids = [entry.get("task_id") for entry in entries]
    if len(ids) != len(set(ids)):
        problems.append("manifest has duplicate task_id entries")
    if not entries:
        problems.append("manifest has no tasks")
        return problems
    split_counts = Counter(entry.get("split") for entry in entries)
    for split in SPLITS:
        if split_counts.get(split, 0) < 1:
            problems.append(f"manifest split '{split}' has no tasks")
    family_counts = Counter(entry.get("task_family") for entry in entries)
    for family in schema.TASK_FAMILIES:
        if family_counts.get(family, 0) < 4:
            problems.append(f"manifest family '{family}' has fewer than 4 tasks")
    return problems


def main() -> int:
    try:
        tasks = load_tasks()
        seeds = load_seed_states()
    except (schema.SchemaError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[generate] dataset load failed: {exc}", file=sys.stderr)
        return 1

    problems: list[str] = []
    problems.extend(validate_seed_references(tasks, seeds))
    problems.extend(validate_split_map(tasks))
    problems.extend(validate_smoke(tasks))
    manifest = build_manifest(tasks)
    problems.extend(check_leakage(tasks, manifest))
    problems.extend(check_manifest_structure(manifest))

    if problems:
        print(
            f"[generate] {len(problems)} validation/leakage problem(s):",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(text, encoding="utf-8", newline="\n")

    splits = Counter(entry["split"] for entry in manifest["tasks"])
    families = Counter(entry["task_family"] for entry in manifest["tasks"])
    print(f"[generate] wrote {MANIFEST_PATH.relative_to(ROOT)}")
    print(f"[generate] tasks={len(tasks)} seeds={len(seeds)} leakage=0")
    print("[generate] splits: " + ", ".join(f"{name}={splits.get(name, 0)}" for name in SPLITS))
    print(
        "[generate] families: "
        + ", ".join(f"{name}={families.get(name, 0)}" for name in schema.TASK_FAMILIES)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
