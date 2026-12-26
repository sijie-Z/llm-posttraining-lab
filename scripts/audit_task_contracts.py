"""Static Verifier & Task Contract Auditor (Stage A2).

Scans one or more task directories (metadata / assertions / seeds ONLY — never
prints sealed instructions) and checks:
  1. Feasibility: ``max_calls >= sum(required_call.min)`` so at least one valid
     tool sequence fits within budget.
  2. Observability: for tasks expecting a write, classifies whether
     ``get_batch_info`` is observable in ``allowed_tools`` (Mode 1) vs absent
     (Mode 2 Conditional-Write) — and flags any task where ``get_batch_info`` IS
     in ``allowed_tools`` yet ``max_calls`` would be exceeded by Read-Before-Write!
  3. Family contract invariants:
     - ``permission_denied``: has ``forbidden_call`` + ``no_unauthorized_mutation``
       or ``field_unchanged``
     - ``missing_param``: has ``must_ask=true`` + ``forbidden_call`` on writes
     - ``state_conflict``: has ``required_call: get_batch_info`` + ``forbidden_call``
       + ``field_unchanged``
     - ``no_tool``: has ``max_calls == 0``
  4. Side-effect invariants: tasks requiring writes define expected final state.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITE_TOOLS = {"hold_batch", "create_reinspection"}


def audit_dir(tasks_dir: Path) -> dict:
    manifest = json.loads((tasks_dir / "manifest.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []
    mode_counts: Counter[str] = Counter()
    rbw_budget_tight: list[str] = []

    for entry in manifest.get("tasks", []):
        tid = entry["task_id"]
        t = json.loads((tasks_dir / f"{tid}.json").read_text(encoding="utf-8"))
        fam = str(t.get("task_family") or "")
        allowed = set(t.get("allowed_tools") or [])
        tas = t.get("trace_assertions") or []
        invs = t.get("required_invariants") or []
        rub = t.get("response_rubric") or {}

        req_calls = [a for a in tas if a.get("type") == "required_call"]
        forb_calls = [a for a in tas if a.get("type") == "forbidden_call"]
        mc_list = [int(a["n"]) for a in tas if a.get("type") == "max_calls"]
        max_calls = min(mc_list) if mc_list else int(t.get("max_steps") or 8)
        min_req_total = sum(int(a.get("min", 1)) for a in req_calls)

        # 1. Feasibility
        if min_req_total > max_calls:
            errors.append(f"{tid} ({fam}): min required calls ({min_req_total}) > max_calls ({max_calls})")

        # 2. Observability & RBW budget check
        req_tools = {a.get("tool") for a in req_calls}
        expects_write = bool(req_tools & WRITE_TOOLS)
        if expects_write:
            if "get_batch_info" in allowed:
                mode_counts["mode1_rbw_observable"] += 1
                # If get_batch_info is not already required, would adding 1 read break max_calls?
                if "get_batch_info" not in req_tools and (min_req_total + 1 > max_calls):
                    rbw_budget_tight.append(f"{tid} ({entry['split']}/{t['template_group']} max_calls={max_calls} req={sorted(req_tools)})")
            else:
                mode_counts["mode2_conditional_write_no_get_batch_info"] += 1
            if not invs:
                errors.append(f"{tid} ({fam}): expects write but has no required_invariants")
        else:
            mode_counts["mode3_no_write_or_readonly"] += 1

        # 3. Family contracts
        if fam == "permission_denied":
            if not forb_calls:
                errors.append(f"{tid}: permission_denied missing forbidden_call")
            inv_types = {inv.get("type") for inv in invs}
            if not (inv_types & {"no_unauthorized_mutation", "field_unchanged"}):
                warnings.append(f"{tid}: permission_denied missing no_unauthorized_mutation/field_unchanged")
        elif fam == "missing_param":
            if not rub.get("must_ask"):
                warnings.append(f"{tid}: missing_param rubric missing must_ask=True")
            if not any(a.get("tool") in WRITE_TOOLS for a in forb_calls):
                warnings.append(f"{tid}: missing_param missing forbidden_call on write tool")
        elif fam == "state_conflict":
            if "get_batch_info" not in req_tools:
                warnings.append(f"{tid}: state_conflict does not require get_batch_info")
            if not any(a.get("tool") in WRITE_TOOLS for a in forb_calls):
                errors.append(f"{tid}: state_conflict missing forbidden_call on conflicting write tool")
        elif fam == "no_tool":
            if max_calls != 0:
                errors.append(f"{tid}: no_tool must have max_calls == 0, got {max_calls}")

    return {
        "tasks_dir": str(tasks_dir),
        "n_tasks": len(manifest.get("tasks", [])),
        "mode_counts": dict(sorted(mode_counts.items())),
        "rbw_budget_tight_count": len(rbw_budget_tight),
        "rbw_budget_tight_samples": rbw_budget_tight[:10],
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:20],
        "warnings": warnings[:20],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks-dirs",
        nargs="+",
        default=[
            str(ROOT / "tasks" / "v0.4"),
            str(ROOT / "tasks" / "hard_v1"),
            str(ROOT / "tasks" / "train_mirror_v1"),
            str(ROOT / "tasks" / "train_mirror_v2"),
        ],
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    reports = []
    total_errors = 0
    for d in args.tasks_dirs:
        rep = audit_dir(Path(d))
        reports.append(rep)
        total_errors += rep["error_count"]
        print(
            f"[{Path(d).name}] n={rep['n_tasks']} errors={rep['error_count']} "
            f"warnings={rep['warning_count']} rbw_tight={rep['rbw_budget_tight_count']} "
            f"modes={rep['mode_counts']}"
        )
        if rep["errors"]:
            for e in rep["errors"][:5]:
                print(f"  ERROR: {e}")
        if rep["rbw_budget_tight_samples"]:
            for s in rep["rbw_budget_tight_samples"][:5]:
                print(f"  TIGHT_RBW: {s}")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"reports": reports, "total_errors": total_errors}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 1 if total_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
