"""Phase 4: sample real-model trajectories on the v0.4 train split.

Run on a cloud GPU (Colab).  The model runtime is imported lazily, so the
repository's CPU-only test suite never imports torch/transformers.

Examples:
    python scripts/sample_trajectories.py --dry-run --limit 3 --attempts 1
    python scripts/sample_trajectories.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --split train --attempts 8 --max-new-tokens 256 \
        --out "../Data/batch3_sampling/run-001"

Outputs (under --out):
    summary.json / summary.md   per-family success rate, token totals, wall time
    attempts.jsonl              one row per trial (written after every task)
    trajectories_passed.jsonl   messages for Verifier-passed trials

Use ``--resume`` to skip tasks whose complete attempts are already present.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab import schema  # noqa: E402
from ailab.hermes import format_tool_call  # noqa: E402
from ailab.harness import run_tasks  # noqa: E402
from ailab.model_policy import ModelPolicy  # noqa: E402


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_split(tasks_dir: Path, manifest_path: Path, split: str) -> tuple[list[dict], dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["task_id"]: entry for entry in manifest.get("tasks", [])}
    tasks: list[dict] = []
    for path in sorted(tasks_dir.glob("T-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = entries.get(data["task_id"])
        if entry is None or entry.get("split") != split:
            continue
        data["split"] = split
        schema.validate_task(data)
        tasks.append(data)
    seeds: dict[str, dict] = {}
    for path in sorted((tasks_dir / "seeds").glob("S-*.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))
        seeds[seed["state_id"]] = seed
    missing = [task["initial_state_ref"] for task in tasks if task["initial_state_ref"] not in seeds]
    if missing:
        raise SystemExit(f"missing seeds: {sorted(set(missing))}")
    if not tasks:
        raise SystemExit(f"no tasks for split {split!r} in {tasks_dir}")
    return tasks, seeds


class ScriptedModel:
    """Dry-run model: replays the v0.4 smoke script through the Hermes path."""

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


class HFModel:
    """Minimal transformers wrapper; imports torch/transformers lazily."""

    def __init__(self, model_id: str, *, load_in_4bit: bool = False, dtype: str = "auto") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        kwargs = {
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = (
                "auto" if dtype == "auto" else getattr(torch, dtype)
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

    def generate(self, messages, *, max_new_tokens, temperature, top_p, seed, tools=None):
        torch = self.torch
        torch.manual_seed(int(seed))
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            template_kwargs["tools"] = tools
        try:
            prompt = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            # Older templates do not accept tools; fall back to the manual prompt.
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=float(temperature) > 0,
                temperature=max(float(temperature), 1e-5),
                top_p=float(top_p),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text, {
            "tokens_in": int(inputs["input_ids"].shape[-1]),
            "tokens_out": int(generated.shape[-1]),
        }


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "cpu/dry-run"


def _rate(passed: int, attempts: int) -> float | None:
    return passed / attempts if attempts else None


def write_summary(
    out_dir: Path,
    *,
    model_id: str,
    args: argparse.Namespace,
    results: list[dict],
    wall_seconds: float,
    started: str,
) -> dict:
    by_family: dict[str, dict] = defaultdict(
        lambda: {"attempts": 0, "passed": 0, "tokens_in": 0, "tokens_out": 0}
    )
    for row in results:
        family = str(row.get("task_family") or "unknown")
        bucket = by_family[family]
        bucket["attempts"] += 1
        bucket["passed"] += 1 if row.get("passed") else 0
        bucket["tokens_in"] += int(row.get("tokens_in") or 0)
        bucket["tokens_out"] += int(row.get("tokens_out") or 0)
    for bucket in by_family.values():
        bucket["success_rate"] = _rate(bucket["passed"], bucket["attempts"])

    total_attempts = len(results)
    total_passed = sum(1 for row in results if row.get("passed"))
    summary = {
        "model": model_id,
        "split": args.split,
        "tasks": len({row.get("task_id") for row in results}),
        "attempts_per_task": args.attempts,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "top_p": args.top_p,
        "started_utc": started,
        "finished_utc": utc_now(),
        "wall_seconds": round(wall_seconds, 3),
        "gpu_hours": round(wall_seconds / 3600.0, 4),
        "gpu": gpu_name(),
        "overall": {
            "attempts": total_attempts,
            "passed": total_passed,
            "success_rate": _rate(total_passed, total_attempts),
            "tokens_in": sum(int(row.get("tokens_in") or 0) for row in results),
            "tokens_out": sum(int(row.get("tokens_out") or 0) for row in results),
        },
        "by_family": dict(sorted(by_family.items())),
        "families_below_20pct": sorted(
            family
            for family, bucket in by_family.items()
            if bucket["success_rate"] is not None and bucket["success_rate"] < 0.20
        ),
        "note": "Success = Verifier pass. This is model sampling, not a human audit.",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lines = [
        "# Phase 4 sampling summary",
        "",
        f"- Model: `{model_id}`",
        f"- Split: `{args.split}`; tasks: {summary['tasks']}; attempts/task: {args.attempts}",
        f"- Temperature: {args.temperature}; max_new_tokens: {args.max_new_tokens}",
        f"- Wall time: {summary['wall_seconds']} s ({summary['gpu_hours']} GPU-hours); GPU: {summary['gpu']}",
        f"- Overall: {total_passed}/{total_attempts} = "
        f"{(summary['overall']['success_rate'] or 0) * 100:.1f}%",
        "",
        "| family | passed | attempts | success | tokens in/out |",
        "|---|---:|---:|---:|---:|",
    ]
    for family, bucket in sorted(by_family.items()):
        rate = bucket["success_rate"] or 0.0
        lines.append(
            f"| {family} | {bucket['passed']} | {bucket['attempts']} | "
            f"{rate * 100:.1f}% | {bucket['tokens_in']}/{bucket['tokens_out']} |"
        )
    if summary["families_below_20pct"]:
        lines += [
            "",
            "Families below 20%: " + ", ".join(summary["families_below_20pct"]),
            "",
            "Per the data plan, add easier instances for those families before training.",
        ]
    lines += [
        "",
        "Success is the deterministic Verifier's pass, not a human judgment.",
        "CU billing is shown by the Colab UI; GPU-hours are logged here.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _slim_row(row: dict) -> dict:
    return {
        key: row.get(key)
        for key in (
            "task_id",
            "template_id",
            "task_family",
            "split",
            "trial",
            "passed",
            "steps",
            "tool_calls",
            "error_calls",
            "tokens_in",
            "tokens_out",
            "wall_ms",
            "final_answer",
        )
    }


def _trajectory_record(row: dict, trajectory: dict) -> dict:
    return {
        "task_id": row.get("task_id"),
        "task_family": row.get("task_family"),
        "trial": row.get("trial"),
        "messages": trajectory.get("messages"),
        "final_answer": trajectory.get("final_answer"),
        "tokens_in": row.get("tokens_in"),
        "tokens_out": row.get("tokens_out"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", default=str(ROOT / "tasks" / "v0.4"))
    parser.add_argument("--manifest", default=str(ROOT / "tasks" / "v0.4" / "manifest.json"))
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--splits",
        default="",
        help="comma-separated eval splits, e.g. dev,validation,generalization",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="sample only the first N tasks")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--dry-run", action="store_true", help="replay smoke via the Hermes path; no model")
    parser.add_argument("--resume", action="store_true", help="skip tasks with a complete attempts file")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.attempts < 1:
        parser.error("--attempts must be >= 1")

    tasks_dir = Path(args.tasks_dir)
    if args.splits:
        split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
        if not split_names:
            parser.error("--splits must contain at least one split")
        tasks = []
        seeds: dict[str, dict] = {}
        for split_name in split_names:
            split_tasks, split_seeds = load_split(
                tasks_dir, Path(args.manifest), split_name
            )
            tasks.extend(split_tasks)
            seeds.update(split_seeds)
        args.split = ",".join(split_names)
    else:
        tasks, seeds = load_split(tasks_dir, Path(args.manifest), args.split)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT.parent / "Data" / "batch3_sampling" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = out_dir / "attempts.jsonl"
    trajectories_path = out_dir / "trajectories_passed.jsonl"

    results: list[dict] = []
    completed: set[str] = set()
    if args.resume and attempts_path.is_file():
        existing = _load_jsonl(attempts_path)
        by_task: dict[str, list[dict]] = defaultdict(list)
        for row in existing:
            by_task[str(row.get("task_id"))].append(row)
        completed = {
            task_id
            for task_id, rows in by_task.items()
            if len(rows) >= args.attempts
        }
        results = [row for task_id in completed for row in by_task[task_id]]
        attempts_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in results
            ),
            encoding="utf-8",
            newline="\n",
        )
        if trajectories_path.is_file():
            kept = [
                row
                for row in _load_jsonl(trajectories_path)
                if str(row.get("task_id")) in completed
            ]
            trajectories_path.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in kept
                ),
                encoding="utf-8",
                newline="\n",
            )
        print(f"resume: {len(completed)} task(s) already complete", flush=True)
    else:
        attempts_path.write_text("", encoding="utf-8", newline="\n")
        trajectories_path.write_text("", encoding="utf-8", newline="\n")

    pending = [task for task in tasks if str(task.get("task_id")) not in completed]
    started = utc_now()
    start = time.perf_counter()
    if args.dry_run:
        smoke = json.loads((tasks_dir / "smoke.json").read_text(encoding="utf-8"))
        model = ScriptedModel(smoke)
        model_id = "scripted-dry-run"
    else:
        model = HFModel(args.model, load_in_4bit=args.load_in_4bit, dtype=args.dtype)
        model_id = args.model
    policy = ModelPolicy(
        model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    for index, task in enumerate(pending, start=1):
        outcome = run_tasks([task], seeds, policy, trials=args.attempts, k=1)
        rows = outcome["results"]
        new_trajectories = policy.trajectories[-args.attempts :]
        results.extend(rows)
        _append_jsonl(attempts_path, [_slim_row(row) for row in rows])
        _append_jsonl(
            trajectories_path,
            [
                _trajectory_record(row, trajectory)
                for row, trajectory in zip(rows, new_trajectories)
                if row.get("passed")
            ],
        )
        passed = sum(1 for row in rows if row.get("passed"))
        print(
            f"[{index}/{len(pending)}] {task['task_id']} {task.get('task_family')} "
            f"{passed}/{args.attempts}",
            flush=True,
        )
        write_summary(
            out_dir,
            model_id=model_id,
            args=args,
            results=results,
            wall_seconds=time.perf_counter() - start,
            started=started,
        )

    wall_seconds = time.perf_counter() - start
    summary = write_summary(
        out_dir,
        model_id=model_id,
        args=args,
        results=results,
        wall_seconds=wall_seconds,
        started=started,
    )
    passed_count = sum(1 for row in results if row.get("passed"))
    print(
        f"summary: {out_dir / 'summary.md'} | passed={passed_count}/{len(results)} | "
        f"wall={wall_seconds:.1f}s | gpu={summary['gpu']}",
        flush=True,
    )
    print(
        "CU: Colab shows compute-unit usage in its UI; GPU-hours are recorded in summary.json.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
