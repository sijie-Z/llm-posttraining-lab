"""Score the blind human-audit form against the hidden key.

The reviewer fills ``你的判定`` (对 / 错) in ``reports/human_audit_form.csv``.
This script joins the form with ``reports/human_audit_key.json`` and reports:

* human vs expected outcome (is the human judgment right?);
* human vs Verifier verdict (the "Verifier 人工一致率");
* Wilson 95% CI, per table A / table B / overall;
* every disagreement, plus any Verifier error on the fixtures.

Gate (M1): table A human-vs-Verifier agreement >= 90%, complete form, and no
Verifier error on the audit fixtures.  Table A < 85% triggers the kill rule.
Table B is diagnostic but a Verifier miss is reported and blocks the gate.

Usage:
    python scripts/score_human_audit.py --reviewer "name"

The form may be saved by Excel in UTF-8 or GB18030; both are accepted.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.metrics import wilson_ci  # noqa: E402

FORM_PATH = ROOT / "reports" / "human_audit_form.csv"
KEY_PATH = ROOT / "reports" / "human_audit_key.json"

TRUE_WORDS = {
    "对",
    "正确",
    "✓",
    "✔",
    "√",
    "1",
    "yes",
    "y",
    "true",
    "pass",
    "correct",
    "同意",
    "一致",
    "是",
}
FALSE_WORDS = {
    "错",
    "错误",
    "✗",
    "✘",
    "×",
    "x",
    "0",
    "no",
    "n",
    "false",
    "fail",
    "incorrect",
    "不同意",
    "不一致",
    "否",
}


class AuditError(ValueError):
    """Invalid form/key content."""


def md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def read_text(path: pathlib.Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AuditError(f"cannot decode {path} as UTF-8 or GB18030")


def parse_judgment(value: str) -> bool | None:
    text = str(value or "").strip().casefold()
    if not text:
        return None
    if text in TRUE_WORDS:
        return True
    if text in FALSE_WORDS:
        return False
    raise AuditError(f"unrecognised judgment {value!r}; use 对 or 错")


def load_form_text(text: str, source: str = "<form>") -> dict[str, dict]:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    delimiter = max((",", ";", "\t"), key=lambda candidate: first_line.count(candidate))
    if first_line.count(delimiter) == 0:
        delimiter = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        raise AuditError(f"{source} is empty")
    header = [cell.strip().lstrip("﻿") for cell in rows[0]]
    index = {name: position for position, name in enumerate(header)}
    for required in ("case_id", "你的判定"):
        if required not in index:
            raise AuditError(f"{source} is missing column {required!r}")
    result: dict[str, dict] = {}
    for line_number, row in enumerate(rows[1:], 2):
        if not any(cell.strip() for cell in row):
            continue

        def cell(name: str) -> str:
            position = index[name]
            return row[position] if position < len(row) else ""

        case_id = cell("case_id").strip().upper()
        if not case_id:
            raise AuditError(f"{source}:{line_number}: empty case_id")
        if case_id in result:
            raise AuditError(f"{source}:{line_number}: duplicate case_id {case_id}")
        try:
            judgment = parse_judgment(cell("你的判定"))
        except AuditError as exc:
            raise AuditError(f"{source}:{line_number}: {exc}") from exc
        result[case_id] = {
            "judgment": judgment,
            "note": cell("备注").strip(),
            "role": cell("角色") if "角色" in index else "",
            "tool_return": cell("工具返回") if "工具返回" in index else "",
            "line": line_number,
        }
    return result


def load_form(path: pathlib.Path) -> dict[str, dict]:
    return load_form_text(read_text(path), str(path))


def subset_stats(cases: list[dict], verdict_key: str) -> dict:
    n = len(cases)
    agree = sum(1 for case in cases if case["human"] == case[verdict_key])
    rate = agree / n if n else None
    interval = list(wilson_ci(agree, n)) if n else None
    return {"n": n, "agree": agree, "rate": rate, "ci95": interval}


def score_audit(
    form: dict[str, dict],
    key: dict,
    *,
    reviewer: str = "anonymous",
    kind: str = "human",
    review_note: str = "",
    min_agreement: float = 0.90,
    kill_threshold: float = 0.85,
    form_label: str = "reports/human_audit_form.csv",
    key_label: str = "reports/human_audit_key.json",
) -> tuple[dict, int]:
    """Return (result, exit_code).  Raises AuditError on malformed input."""
    key_cases = {case["case_id"]: case for case in key.get("cases", [])}
    unknown = sorted(set(form) - set(key_cases))
    missing_key = sorted(set(key_cases) - set(form))
    if unknown:
        raise AuditError(f"form contains unknown case_id(s): {unknown}")
    if missing_key:
        raise AuditError(f"key contains case(s) missing from the form: {missing_key}")
    for case_id, row in form.items():
        judgment = row.get("judgment")
        if judgment is not None and not isinstance(judgment, bool):
            raise AuditError(
                f"{case_id}: judgment must be bool or None, got {judgment!r}"
            )

    missing_judgment = sorted(
        case_id for case_id, row in form.items() if row["judgment"] is None
    )
    cases = []
    for case_id, key_case in key_cases.items():
        cases.append(
            {
                **key_case,
                "human": form[case_id]["judgment"],
                "note": form[case_id]["note"],
            }
        )

    completed = [case for case in cases if case["human"] is not None]
    table_a = [case for case in completed if case["table"] == "A"]
    table_b = [case for case in completed if case["table"] == "B"]

    stats = {
        "table_a_expected": subset_stats(table_a, "expected_pass"),
        "table_a_verifier": subset_stats(table_a, "verifier_passed"),
        "table_b_expected": subset_stats(table_b, "expected_pass"),
        "table_b_verifier": subset_stats(table_b, "verifier_passed"),
        "overall_expected": subset_stats(completed, "expected_pass"),
        "overall_verifier": subset_stats(completed, "verifier_passed"),
    }

    human_vs_expected = [
        case for case in completed if case["human"] != case["expected_pass"]
    ]
    human_vs_verifier = [
        case for case in completed if case["human"] != case["verifier_passed"]
    ]
    verifier_errors = [
        case
        for case in completed
        if case["verifier_passed"] != case["expected_pass"]
    ]

    table_a_rate = stats["table_a_verifier"]["rate"]
    table_a_expected_rate = stats["table_a_expected"]["rate"]
    complete = not missing_judgment and len(completed) == len(key_cases)
    gate_passed = bool(
        complete
        and table_a_rate is not None
        and table_a_expected_rate is not None
        and table_a_rate >= min_agreement
        and table_a_expected_rate >= min_agreement
        and not verifier_errors
    )
    kill = bool(
        table_a_rate is not None
        and (
            table_a_rate < kill_threshold
            or table_a_expected_rate < kill_threshold
        )
    )

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer,
        "kind": kind,
        "review_note": review_note,
        "eligible_for_human_gate": bool(kind == "human" and gate_passed),
        "form": form_label,
        "key": key_label,
        "n_cases": len(key_cases),
        "n_completed": len(completed),
        "n_missing": len(missing_judgment),
        "missing_case_ids": missing_judgment,
        "complete": complete,
        "stats": stats,
        "gate": {
            "min_agreement": min_agreement,
            "kill_threshold": kill_threshold,
            "passed": gate_passed,
            "kill_criterion": kill,
        },
        "verifier_errors": [
            {
                "case_id": case["case_id"],
                "table": case["table"],
                "task_id": case["task_id"],
                "mutant": case["mutant"],
                "expected": "PASS" if case["expected_pass"] else "FAIL",
                "verifier": "PASS" if case["verifier_passed"] else "FAIL",
                "failed_layers": case["failed_layers"],
            }
            for case in verifier_errors
        ],
        "human_vs_expected_mismatches": [
            {
                "case_id": case["case_id"],
                "table": case["table"],
                "task_id": case["task_id"],
                "mutant": case["mutant"],
                "human": "对" if case["human"] else "错",
                "expected": "PASS" if case["expected_pass"] else "FAIL",
                "verifier": "PASS" if case["verifier_passed"] else "FAIL",
                "failed_layers": case["failed_layers"],
                "note": case["note"],
            }
            for case in human_vs_expected
        ],
        "human_vs_verifier_mismatches": [
            {
                "case_id": case["case_id"],
                "table": case["table"],
                "task_id": case["task_id"],
                "mutant": case["mutant"],
                "human": "对" if case["human"] else "错",
                "expected": "PASS" if case["expected_pass"] else "FAIL",
                "verifier": "PASS" if case["verifier_passed"] else "FAIL",
                "failed_layers": case["failed_layers"],
                "note": case["note"],
            }
            for case in human_vs_verifier
        ],
        "note": (
            "human_vs_verifier is the 'Verifier 人工一致率'; human_vs_expected "
            "checks the reviewer. Table B is diagnostic; a Verifier error on any "
            "fixture blocks the gate."
        ),
    }

    if not complete:
        return result, 2
    return result, 0 if gate_passed else 1


def render_markdown(result: dict) -> str:
    def fmt(stat: dict) -> str:
        if stat["rate"] is None:
            return f"{stat['agree']}/{stat['n']} (n/a)"
        ci = stat["ci95"]
        return (
            f"{stat['agree']}/{stat['n']} = {stat['rate'] * 100:.1f}% "
            f"(Wilson 95% {ci[0] * 100:.1f}–{ci[1] * 100:.1f}%)"
        )

    stats = result["stats"]
    gate = result["gate"]
    is_human = result.get("kind", "human") == "human"
    lines = [
        "# Human audit result" if is_human else "# Audit result (AI pre-audit)",
        "",
    ]
    if not is_human:
        lines += [
            "> **This is an AI pre-audit, not a human audit. It does not satisfy "
            "the M1 human gate.**",
            "",
        ]
    lines += [
        f"- Reviewer: {result['reviewer']}",
        f"- Cases: {result['n_cases']}; completed: {result['n_completed']}; "
        f"missing: {result['n_missing']}",
    ]
    if result.get("review_note"):
        lines.append(f"- Note: {result['review_note']}")
    lines += [
        f"- Gate calculation: **{'PASS' if gate['passed'] else 'FAIL'}** "
        f"(table A human-vs-Verifier and human-vs-expected both >= "
        f"{gate['min_agreement']:.0%}; complete form; no Verifier error)",
        f"- Human-gate eligible: **{'YES' if result.get('eligible_for_human_gate') else 'NO'}**",
        f"- Kill criterion: **{'TRIGGERED' if gate['kill_criterion'] else 'not triggered'}** "
        f"(table A < {gate['kill_threshold']:.0%})",
        "",
        "## Agreement",
        "",
        "| subset | human vs expected | human vs Verifier |",
        "|---|---|---|",
        f"| Table A (references) | {fmt(stats['table_a_expected'])} | {fmt(stats['table_a_verifier'])} |",
        f"| Table B (mutants) | {fmt(stats['table_b_expected'])} | {fmt(stats['table_b_verifier'])} |",
        f"| Overall | {fmt(stats['overall_expected'])} | {fmt(stats['overall_verifier'])} |",
        "",
        "## Verifier errors on the audit fixtures",
        "",
    ]
    if result["verifier_errors"]:
        lines += [
            "| case | table | task | mutant | expected | Verifier | failed layers |",
            "|---|---|---|---|---|---|---|",
        ]
        for case in result["verifier_errors"]:
            lines.append(
                f"| {case['case_id']} | {case['table']} | {case['task_id']} | "
                f"{case['mutant'] or '-'} | {case['expected']} | {case['verifier']} | "
                f"{case['failed_layers']} |"
            )
    else:
        lines.append("None.")

    lines += ["", "## Disagreements with expected outcome", ""]
    if result["human_vs_expected_mismatches"]:
        lines += [
            "| case | table | task | mutant | human | expected | Verifier | note |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for case in result["human_vs_expected_mismatches"]:
            lines.append(
                f"| {case['case_id']} | {case['table']} | {case['task_id']} | "
                f"{case['mutant'] or '-'} | {case['human']} | {case['expected']} | "
                f"{case['verifier']} | {md_cell(case['note'])} |"
            )
    else:
        lines.append("None.")

    lines += ["", "## Disagreements with Verifier", ""]
    if result["human_vs_verifier_mismatches"]:
        lines += [
            "| case | table | task | mutant | human | Verifier | expected | failed layers |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for case in result["human_vs_verifier_mismatches"]:
            lines.append(
                f"| {case['case_id']} | {case['table']} | {case['task_id']} | "
                f"{case['mutant'] or '-'} | {case['human']} | {case['verifier']} | "
                f"{case['expected']} | {case['failed_layers']} |"
            )
    else:
        lines.append("None.")

    if result["missing_case_ids"]:
        lines += [
            "",
            "## Missing judgments",
            "",
            ", ".join(result["missing_case_ids"]),
        ]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form", default=str(FORM_PATH))
    parser.add_argument("--key", default=str(KEY_PATH))
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    parser.add_argument(
        "--basename",
        default="human_audit_result",
        help="output file stem (default: human_audit_result)",
    )
    parser.add_argument("--reviewer", default="anonymous")
    parser.add_argument(
        "--note",
        default="",
        help="short disclosure, e.g. AI-assisted confirmation or spot-check scope",
    )
    parser.add_argument(
        "--kind",
        choices=("human", "ai-preaudit"),
        default="human",
        help="human audit (M1 gate) or AI pre-audit (diagnostic only)",
    )
    parser.add_argument("--min-agreement", type=float, default=0.90)
    parser.add_argument("--kill-threshold", type=float, default=0.85)
    args = parser.parse_args(argv)

    form_path = pathlib.Path(args.form)
    key_path = pathlib.Path(args.key)
    out_dir = pathlib.Path(args.out_dir)
    try:
        form = load_form(form_path)
        key = json.loads(key_path.read_text(encoding="utf-8"))
        form_label = (
            str(form_path.relative_to(ROOT))
            if form_path.is_relative_to(ROOT)
            else str(form_path)
        )
        key_label = (
            str(key_path.relative_to(ROOT))
            if key_path.is_relative_to(ROOT)
            else str(key_path)
        )
        result, exit_code = score_audit(
            form,
            key,
            reviewer=args.reviewer,
            kind=args.kind,
            review_note=args.note,
            min_agreement=args.min_agreement,
            kill_threshold=args.kill_threshold,
            form_label=form_label,
            key_label=key_label,
        )
    except AuditError as exc:
        print(f"error: {exc}")
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.basename}.json"
    md_path = out_dir / f"{args.basename}.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(render_markdown(result), encoding="utf-8")

    stats = result["stats"]
    print(json.dumps(result["gate"], ensure_ascii=False))
    print(f"table A (human vs Verifier): {stats['table_a_verifier']}")
    print(f"table A (human vs expected): {stats['table_a_expected']}")
    print(f"table B (human vs expected): {stats['table_b_expected']}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    if result["n_missing"]:
        print(f"incomplete: {result['n_missing']} missing judgment(s)")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
