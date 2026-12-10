"""Score the blind human-audit form against the hidden key.

The reviewer fills ``你的判定`` (对 / 错) in ``reports/human_audit_form.csv``.
This script joins the form with ``reports/human_audit_key.json`` and reports:

* human vs expected outcome (is the human judgment right?);
* human vs Verifier verdict (the "Verifier 人工一致率");
* Wilson 95% CI, per table A / table B / overall;
* every disagreement, plus any Verifier error on the fixtures.

Gate (M1): table A human-vs-Verifier and human-vs-expected agreement >= 90%,
complete form, and no Verifier error on the audit fixtures.  The dual Batch 2
scorer additionally requires table B (hard negatives) agreement >= 90% for
each reviewer; a table B below 85% also triggers the kill rule.  A Verifier
miss on either table blocks the gate.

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

from ailab.metrics import cohens_kappa, cohens_kappa_ci, wilson_ci  # noqa: E402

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
            "note": cell("备注").strip() if "备注" in index else "",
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
    min_table_b: float = 0.0,
    kill_threshold: float = 0.85,
    form_label: str = "reports/human_audit_form.csv",
    key_label: str = "reports/human_audit_key.json",
) -> tuple[dict, int]:
    """Return (result, exit_code).  Raises AuditError on malformed input."""
    if (
        not isinstance(min_table_b, (int, float))
        or isinstance(min_table_b, bool)
        or not 0.0 <= float(min_table_b) <= 1.0
    ):
        raise AuditError(f"min_table_b must be within [0, 1], got {min_table_b!r}")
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
    table_b_rate = stats["table_b_verifier"]["rate"]
    table_b_expected_rate = stats["table_b_expected"]["rate"]
    table_b_passed = bool(
        float(min_table_b) <= 0.0
        or (
            table_b_rate is not None
            and table_b_expected_rate is not None
            and table_b_rate >= float(min_table_b)
            and table_b_expected_rate >= float(min_table_b)
        )
    )
    complete = not missing_judgment and len(completed) == len(key_cases)
    gate_passed = bool(
        complete
        and table_a_rate is not None
        and table_a_expected_rate is not None
        and table_a_rate >= min_agreement
        and table_a_expected_rate >= min_agreement
        and table_b_passed
        and not verifier_errors
    )
    table_b_kill = bool(
        float(min_table_b) > 0.0
        and (
            (table_b_rate is not None and table_b_rate < kill_threshold)
            or (
                table_b_expected_rate is not None
                and table_b_expected_rate < kill_threshold
            )
        )
    )
    kill = bool(
        table_b_kill
        or (
            table_a_rate is not None
            and (
                table_a_rate < kill_threshold
                or table_a_expected_rate < kill_threshold
            )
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
            "min_table_b": float(min_table_b),
            "kill_threshold": kill_threshold,
            "passed": gate_passed,
            "table_b_passed": table_b_passed,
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


def _path_label(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _csv_rows(text: str) -> list[list[str]]:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    delimiter = max((",", ";", "\t"), key=lambda candidate: first_line.count(candidate))
    if first_line.count(delimiter) == 0:
        delimiter = ","
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))


def load_forms(
    form_a_path: str | pathlib.Path,
    form_b_path: str | pathlib.Path,
    key_path: str | pathlib.Path,
) -> tuple[dict[str, dict], dict[str, dict], dict]:
    """Load two independent blind forms and the hidden key.

    Returns ``(form_a, form_b, key)``.  Structural problems (unreadable file,
    undecodable text, duplicate/empty case IDs, unknown judgment, malformed
    JSON) raise :class:`AuditError`; the caller turns that into exit code 2.
    """
    form_a = load_form(pathlib.Path(form_a_path))
    form_b = load_form(pathlib.Path(form_b_path))
    key = json.loads(pathlib.Path(key_path).read_text(encoding="utf-8"))
    if not isinstance(key, dict):
        raise AuditError(f"{key_path}: key must be a JSON object")
    if not isinstance(key.get("cases"), list):
        raise AuditError(f"{key_path}: key is missing a 'cases' list")
    return form_a, form_b, key


ADJUDICATION_LABEL_COLUMNS = (
    "judgment",
    "judgement",
    "adjudicated",
    "adjudication",
    "decision",
    "label",
    "final",
    "final_label",
    "最终判定",
    "裁决",
    "判定",
    "你的判定",
    "对错",
)


def load_adjudication_text(text: str, source: str = "<adjudication>") -> dict[str, str]:
    """Parse an adjudication CSV into ``case_id -> raw label``.

    The file must have a case-id column (``case_id`` / ``case`` / ``id``) and
    a label column.  Common English and Chinese label headers are accepted;
    when no known header is present the second column is used.  Labels are
    parsed later so that ``A`` / ``B`` can select one reviewer's original
    judgment.  Every row must carry a non-empty label.
    """
    rows = _csv_rows(text)
    if not rows:
        raise AuditError(f"{source} is empty")
    header = [cell.strip().lstrip("﻿") for cell in rows[0]]
    index = {name: position for position, name in enumerate(header)}
    case_column = next(
        (name for name in ("case_id", "case", "id") if name in index), None
    )
    if case_column is None:
        raise AuditError(f"{source} is missing column 'case_id'")
    label_column = next(
        (name for name in ADJUDICATION_LABEL_COLUMNS if name in index), None
    )
    if label_column is None:
        if len(header) < 2:
            raise AuditError(f"{source} is missing an adjudication label column")
        label_column = header[1]
    result: dict[str, str] = {}
    for line_number, row in enumerate(rows[1:], 2):
        if not any(cell.strip() for cell in row):
            continue

        def cell(name: str) -> str:
            position = index[name]
            return row[position] if position < len(row) else ""

        case_id = cell(case_column).strip().upper()
        if not case_id:
            raise AuditError(f"{source}:{line_number}: empty case_id")
        if case_id in result:
            raise AuditError(f"{source}:{line_number}: duplicate case_id {case_id}")
        value = cell(label_column).strip()
        if not value:
            raise AuditError(
                f"{source}:{line_number}: empty adjudication for {case_id}"
            )
        result[case_id] = value
    return result


def load_adjudication(path: str | pathlib.Path) -> dict[str, str]:
    resolved = pathlib.Path(path)
    return load_adjudication_text(read_text(resolved), str(resolved))


def _resolve_adjudication(
    raw: dict[str, str],
    form_a: dict[str, dict],
    form_b: dict[str, dict],
) -> dict[str, bool]:
    resolved: dict[str, bool] = {}
    for case_id, value in raw.items():
        text = str(value).strip().casefold()
        if text in ("a", "reviewer_a", "reviewer-a", "reviewer a"):
            label = form_a.get(case_id, {}).get("judgment")
        elif text in ("b", "reviewer_b", "reviewer-b", "reviewer b"):
            label = form_b.get(case_id, {}).get("judgment")
        else:
            try:
                label = parse_judgment(value)
            except AuditError as exc:
                raise AuditError(f"adjudication {case_id}: {exc}") from exc
        if not isinstance(label, bool):
            raise AuditError(
                f"adjudication {case_id}: cannot resolve {value!r} to 对/错"
            )
        resolved[case_id] = label
    return resolved


def _prepare_key(key: dict, key_label: str) -> dict:
    """Return a copy of ``key`` with stable uppercase case IDs and defaults.

    The v0.2 key (43 cases) and the future 60-case key both use the same core
    fields; optional display fields are defaulted so a leaner key does not
    crash the scorer.  Duplicate IDs and non-bool outcomes are rejected.
    """
    raw_cases = key.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise AuditError(f"{key_label}: key has no cases")
    seen: set[str] = set()
    cases: list[dict] = []
    for position, raw_case in enumerate(raw_cases, 1):
        if not isinstance(raw_case, dict):
            raise AuditError(f"{key_label}: case #{position} is not an object")
        case_id = str(raw_case.get("case_id", "")).strip().upper()
        if not case_id:
            raise AuditError(f"{key_label}: case #{position} has an empty case_id")
        if case_id in seen:
            raise AuditError(f"{key_label}: duplicate case_id {case_id}")
        seen.add(case_id)
        case = dict(raw_case)
        case["case_id"] = case_id
        case.setdefault("table", "?")
        case.setdefault("task_id", "")
        case.setdefault("mutant", "")
        case.setdefault("failed_layers", "-")
        for field in ("expected_pass", "verifier_passed"):
            if not isinstance(case.get(field), bool):
                raise AuditError(
                    f"{key_label}: case {case_id} field {field} must be a bool"
                )
        cases.append(case)
    prepared = dict(key)
    prepared["cases"] = cases
    return prepared


def _validate_dual_forms(
    form_a: dict[str, dict],
    form_b: dict[str, dict],
    key_cases: dict[str, dict],
) -> dict:
    ids_a = set(form_a)
    ids_b = set(form_b)
    ids_key = set(key_cases)
    errors: list[str] = []
    if ids_a != ids_b:
        only_a = sorted(ids_a - ids_b)
        only_b = sorted(ids_b - ids_a)
        errors.append(
            f"form A and form B case_id sets differ (only A: {only_a}; only B: {only_b})"
        )
    unknown_a = sorted(ids_a - ids_key)
    unknown_b = sorted(ids_b - ids_key)
    if unknown_a:
        errors.append(f"form A contains unknown case_id(s): {unknown_a}")
    if unknown_b:
        errors.append(f"form B contains unknown case_id(s): {unknown_b}")
    missing_a = sorted(ids_key - ids_a)
    missing_b = sorted(ids_key - ids_b)
    if missing_a:
        errors.append(f"form A is missing key case(s): {missing_a}")
    if missing_b:
        errors.append(f"form B is missing key case(s): {missing_b}")
    missing_judgments_a = sorted(
        case_id for case_id, row in form_a.items() if row.get("judgment") is None
    )
    missing_judgments_b = sorted(
        case_id for case_id, row in form_b.items() if row.get("judgment") is None
    )
    if missing_judgments_a:
        errors.append(
            f"form A is incomplete; missing judgment(s): {missing_judgments_a}"
        )
    if missing_judgments_b:
        errors.append(
            f"form B is incomplete; missing judgment(s): {missing_judgments_b}"
        )
    return {
        "ok": not errors,
        "errors": errors,
        "case_sets_equal": ids_a == ids_b,
        "key_case_set_matched": ids_a == ids_key and ids_b == ids_key,
        "unknown_case_ids": {"a": unknown_a, "b": unknown_b},
        "missing_case_ids": {"a": missing_a, "b": missing_b},
        "missing_judgments": {"a": missing_judgments_a, "b": missing_judgments_b},
        "complete": {
            "a": not missing_judgments_a and not missing_a,
            "b": not missing_judgments_b and not missing_b,
        },
        "n_cases": len(ids_key),
    }


def _subset_stats_for_labels(
    cases: list[dict], labels: dict[str, bool], verdict_key: str
) -> dict:
    n = len(cases)
    agree = 0
    for case in cases:
        label = labels.get(case["case_id"])
        if label is not None and label == case[verdict_key]:
            agree += 1
    rate = agree / n if n else None
    interval = list(wilson_ci(agree, n)) if n else None
    return {"n": n, "agree": agree, "rate": rate, "ci95": interval}


def _reliability(pairs: list[tuple[bool, bool]]) -> dict:
    stats = cohens_kappa(pairs)
    interval = cohens_kappa_ci(pairs)
    return {
        "n": stats["n"],
        "observed_agreement": stats["observed_agreement"],
        "expected_agreement": stats["expected_agreement"],
        "kappa": stats["kappa"],
        "ci95": list(interval) if interval is not None else None,
    }


def _verifier_error_rows(cases: list[dict]) -> list[dict]:
    return [
        {
            "case_id": case["case_id"],
            "table": case.get("table", "?"),
            "task_id": case.get("task_id", ""),
            "mutant": case.get("mutant", ""),
            "expected": "PASS" if case["expected_pass"] else "FAIL",
            "verifier": "PASS" if case["verifier_passed"] else "FAIL",
            "failed_layers": case.get("failed_layers", "-"),
        }
        for case in cases
        if case["verifier_passed"] != case["expected_pass"]
    ]


def _negative_kind_lookup(key: dict, cases: list[dict]) -> tuple[dict[str, str], bool]:
    """Resolve per-case negative kinds from case fields or a top-level map."""
    top = key.get("negative_kind")
    alternative = key.get("negative_kinds")
    mapping: dict[str, object] = {}
    if isinstance(top, dict):
        mapping.update({str(name).upper(): value for name, value in top.items()})
    if isinstance(alternative, dict):
        mapping.update(
            {str(name).upper(): value for name, value in alternative.items()}
        )
    present = isinstance(top, dict) or isinstance(alternative, dict)
    kinds: dict[str, str] = {}
    for case in cases:
        value = case.get("negative_kind")
        if value is None:
            value = mapping.get(case["case_id"])
        if value is None:
            continue
        present = True
        text = str(value).strip()
        if text:
            kinds[case["case_id"]] = text
    return kinds, present


def _base_dual_result(
    *,
    reviewer_a: str,
    reviewer_b: str,
    kind: str,
    form_a_label: str,
    form_b_label: str,
    key_label: str,
    adjudication_label: str | None,
    n_cases: int,
    min_table_b: float = 0.90,
) -> dict:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "dual",
        "reviewers": {"a": reviewer_a, "b": reviewer_b},
        "reviewer_a": reviewer_a,
        "reviewer_b": reviewer_b,
        "kind": kind,
        "form_a": form_a_label,
        "form_b": form_b_label,
        "key": key_label,
        "adjudication": adjudication_label,
        "n_cases": n_cases,
        "per_reviewer": {},
        "kappa": None,
        "kappa_by_table": {},
        "human_human_disagreements": [],
        "adjudicated": {},
        "dual_gate": {
            "passed": False,
            "min_table_b": float(min_table_b),
            "unadjudicated": False,
            "checks": {},
            "failures": [],
        },
        "unadjudicated": False,
        "eligible_for_human_gate": False,
        "verifier_errors": [],
        "tables": {},
    }


def _invalid_dual_result(
    base: dict,
    validation: dict,
    form_a: dict[str, dict],
    form_b: dict[str, dict],
    key_cases: list[dict],
    *,
    min_agreement: float,
    kill_threshold: float,
    min_kappa: float,
    min_table_b: float = 0.90,
) -> tuple[dict, int]:
    result = dict(base)
    missing_a = validation["missing_judgments"]["a"]
    missing_b = validation["missing_judgments"]["b"]
    result["complete"] = False
    result["validation"] = validation
    result["n_completed"] = {
        "a": len(form_a) - len(missing_a),
        "b": len(form_b) - len(missing_b),
    }
    result["n_missing"] = {"a": len(missing_a), "b": len(missing_b)}
    result["missing_case_ids"] = sorted(set(missing_a) | set(missing_b))
    result["verifier_errors"] = _verifier_error_rows(key_cases)
    result["dual_gate"] = {
        "passed": False,
        "min_agreement": float(min_agreement),
        "min_table_b": float(min_table_b),
        "kill_threshold": float(kill_threshold),
        "min_kappa": float(min_kappa),
        "kappa_rule": None,
        "unadjudicated": False,
        "checks": {
            "valid_forms": False,
            "both_reviewers_pass": False,
            "table_b": False,
            "kappa": False,
            "no_verifier_errors": not result["verifier_errors"],
            "no_unadjudicated_disagreements": True,
        },
        "failures": list(validation["errors"]),
    }
    return result, 2


def score_dual_audit(
    form_a_path: str | pathlib.Path,
    form_b_path: str | pathlib.Path,
    key_path: str | pathlib.Path,
    reviewer_a: str,
    reviewer_b: str,
    min_agreement: float = 0.90,
    kill_threshold: float = 0.85,
    min_kappa: float = 0.60,
    min_table_b: float = 0.90,
    adjudication_path: str | pathlib.Path | None = None,
    kind: str = "human",
) -> tuple[dict, int]:
    """Score two independent blind reviews against one hidden key.

    Each reviewer must pass both table A (references) and table B (hard
    negatives) at ``min_agreement``; table B below ``kill_threshold`` kills the
    audit.  Returns ``(result, exit_code)``.  Exit code 2 means the forms are
    incomplete, their case sets do not match each other or the key, or the
    adjudication does not cover exactly the human-human disagreements.  With
    valid inputs, the code is 0 when the dual gate passes and 1 when it fails.
    """
    for name, value in (
        ("min_agreement", min_agreement),
        ("kill_threshold", kill_threshold),
        ("min_kappa", min_kappa),
        ("min_table_b", min_table_b),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0.0 <= float(value) <= 1.0
        ):
            raise AuditError(f"{name} must be within [0, 1], got {value!r}")

    form_a_path = pathlib.Path(form_a_path)
    form_b_path = pathlib.Path(form_b_path)
    key_path = pathlib.Path(key_path)
    form_a, form_b, raw_key = load_forms(form_a_path, form_b_path, key_path)
    key_label = _path_label(key_path)
    form_a_label = _path_label(form_a_path)
    form_b_label = _path_label(form_b_path)
    adjudication_label = (
        _path_label(pathlib.Path(adjudication_path))
        if adjudication_path is not None
        else None
    )
    key = _prepare_key(raw_key, key_label)
    key_cases = key["cases"]
    by_id = {case["case_id"]: case for case in key_cases}

    base = _base_dual_result(
        reviewer_a=reviewer_a,
        reviewer_b=reviewer_b,
        kind=kind,
        form_a_label=form_a_label,
        form_b_label=form_b_label,
        key_label=key_label,
        adjudication_label=adjudication_label,
        n_cases=len(key_cases),
        min_table_b=min_table_b,
    )
    validation = _validate_dual_forms(form_a, form_b, by_id)
    if not validation["ok"]:
        return _invalid_dual_result(
            base,
            validation,
            form_a,
            form_b,
            key_cases,
            min_agreement=min_agreement,
            kill_threshold=kill_threshold,
            min_kappa=min_kappa,
            min_table_b=min_table_b,
        )

    # Run the existing single-review scorer for each reviewer, keeping its
    # per-reviewer gates and statistics untouched.
    result_a, _code_a = score_audit(
        form_a,
        key,
        reviewer=reviewer_a,
        kind=kind,
        min_agreement=min_agreement,
        min_table_b=min_table_b,
        kill_threshold=kill_threshold,
        form_label=form_a_label,
        key_label=key_label,
    )
    result_b, _code_b = score_audit(
        form_b,
        key,
        reviewer=reviewer_b,
        kind=kind,
        min_agreement=min_agreement,
        min_table_b=min_table_b,
        kill_threshold=kill_threshold,
        form_label=form_b_label,
        key_label=key_label,
    )

    labels_a = {
        case_id: bool(form_a[case_id]["judgment"]) for case_id in by_id
    }
    labels_b = {
        case_id: bool(form_b[case_id]["judgment"]) for case_id in by_id
    }
    ordered_cases = key_cases
    pairs = [
        (labels_a[case["case_id"]], labels_b[case["case_id"]])
        for case in ordered_cases
    ]
    kappa_stats = _reliability(pairs)

    table_order: list[str] = []
    table_groups: dict[str, list[dict]] = {}
    for case in ordered_cases:
        table = str(case.get("table", "?"))
        if table not in table_groups:
            table_groups[table] = []
            table_order.append(table)
        table_groups[table].append(case)
    kappa_by_table = {}
    for table in table_order:
        table_pairs = [
            (labels_a[case["case_id"]], labels_b[case["case_id"]])
            for case in table_groups[table]
        ]
        kappa_by_table[table] = _reliability(table_pairs)

    disagreements = []
    for case in ordered_cases:
        case_id = case["case_id"]
        judgment_a = labels_a[case_id]
        judgment_b = labels_b[case_id]
        if judgment_a == judgment_b:
            continue
        row = {
            "case_id": case_id,
            "table": case.get("table", "?"),
            "task_id": case.get("task_id", ""),
            "mutant": case.get("mutant", ""),
            "reviewer_a": "对" if judgment_a else "错",
            "reviewer_b": "对" if judgment_b else "错",
            "expected": "PASS" if case["expected_pass"] else "FAIL",
            "verifier": "PASS" if case["verifier_passed"] else "FAIL",
            "failed_layers": case.get("failed_layers", "-"),
            "note_a": form_a[case_id].get("note", ""),
            "note_b": form_b[case_id].get("note", ""),
        }
        if "negative_kind" in case:
            row["negative_kind"] = case.get("negative_kind")
        disagreements.append(row)
    disagreement_ids = {row["case_id"] for row in disagreements}

    adjudicated_labels: dict[str, bool] = {}
    adjudicated_payload: dict = {}
    if adjudication_path is not None:
        raw_adjudication = load_adjudication(adjudication_path)
        try:
            adjudicated_labels = _resolve_adjudication(
                raw_adjudication, form_a, form_b
            )
        except AuditError as exc:
            validation = dict(validation)
            validation["ok"] = False
            validation["errors"] = list(validation["errors"]) + [str(exc)]
            return _invalid_dual_result(
                base,
                validation,
                form_a,
                form_b,
                key_cases,
                min_agreement=min_agreement,
                kill_threshold=kill_threshold,
                min_kappa=min_kappa,
            )
        provided_ids = set(adjudicated_labels)
        if provided_ids != disagreement_ids:
            missing = sorted(disagreement_ids - provided_ids)
            extra = sorted(provided_ids - disagreement_ids)
            message = (
                "adjudication must cover exactly the human-human disagreement "
                f"case IDs (missing: {missing}; unexpected: {extra})"
            )
            validation = dict(validation)
            validation["ok"] = False
            validation["errors"] = list(validation["errors"]) + [message]
            return _invalid_dual_result(
                base,
                validation,
                form_a,
                form_b,
                key_cases,
                min_agreement=min_agreement,
                kill_threshold=kill_threshold,
                min_kappa=min_kappa,
            )

    consensus_labels: dict[str, bool] = {}
    for case in ordered_cases:
        case_id = case["case_id"]
        consensus_labels[case_id] = adjudicated_labels.get(
            case_id, labels_a[case_id]
        )
    consensus_cases = [
        {**case, "human": consensus_labels[case["case_id"]]}
        for case in ordered_cases
    ]

    if adjudicated_labels or adjudication_path is not None:
        disagreement_cases = [
            {
                **by_id[row["case_id"]],
                "human": adjudicated_labels[row["case_id"]],
            }
            for row in disagreements
        ]
        table_a_consensus = [
            case for case in consensus_cases if case.get("table") == "A"
        ]
        table_b_consensus = [
            case for case in consensus_cases if case.get("table") == "B"
        ]
        adjudicated_payload = {
            "provided": True,
            "path": adjudication_label,
            "n": len(adjudicated_labels),
            "case_ids": sorted(adjudicated_labels),
            "labels": {
                case_id: "对" if label else "错"
                for case_id, label in sorted(adjudicated_labels.items())
            },
            "overall_verifier": subset_stats(consensus_cases, "verifier_passed"),
            "overall_expected": subset_stats(consensus_cases, "expected_pass"),
            "table_a_verifier": subset_stats(table_a_consensus, "verifier_passed"),
            "table_a_expected": subset_stats(table_a_consensus, "expected_pass"),
            "table_b_verifier": subset_stats(table_b_consensus, "verifier_passed"),
            "table_b_expected": subset_stats(table_b_consensus, "expected_pass"),
            "disagreements_verifier": subset_stats(
                disagreement_cases, "verifier_passed"
            ),
            "disagreements_expected": subset_stats(
                disagreement_cases, "expected_pass"
            ),
        }

    verifier_errors = _verifier_error_rows(ordered_cases)
    per_reviewer_passed = bool(
        result_a["gate"]["passed"] and result_b["gate"]["passed"]
    )
    table_b_passed = bool(
        result_a["gate"].get("table_b_passed", True)
        and result_b["gate"].get("table_b_passed", True)
    )
    kappa_value = kappa_stats["kappa"]
    if kappa_value is None:
        kappa_rule = "observed_agreement"
        kappa_passed = kappa_stats["observed_agreement"] >= min_agreement
    else:
        kappa_rule = "cohens_kappa"
        kappa_passed = kappa_value >= min_kappa
    verifier_error_free = not verifier_errors
    unadjudicated = bool(disagreements) and adjudication_path is None
    dual_passed = bool(
        per_reviewer_passed
        and table_b_passed
        and kappa_passed
        and verifier_error_free
        and not unadjudicated
    )

    failures: list[str] = []
    if not result_a["gate"]["passed"]:
        failures.append(f"reviewer A gate failed ({reviewer_a})")
    if not result_b["gate"]["passed"]:
        failures.append(f"reviewer B gate failed ({reviewer_b})")
    if not table_b_passed:
        failures.append(
            f"table B hard-negative agreement below {float(min_table_b):.2f}"
        )
    if not kappa_passed:
        if kappa_value is None:
            failures.append(
                "Cohen's kappa is undefined and observed agreement "
                f"{kappa_stats['observed_agreement']:.3f} < {min_agreement:.2f}"
            )
        else:
            failures.append(
                f"Cohen's kappa {kappa_value:.3f} < {min_kappa:.2f}"
            )
    if not verifier_error_free:
        failures.append(
            "Verifier error(s) on audit fixtures: "
            + ", ".join(row["case_id"] for row in verifier_errors)
        )
    if unadjudicated:
        failures.append(
            "human-human disagreements are not adjudicated: "
            + ", ".join(row["case_id"] for row in disagreements)
        )

    tables_payload: dict[str, dict] = {}
    for table in table_order:
        table_cases = table_groups[table]
        table_labels_a = {
            case["case_id"]: labels_a[case["case_id"]] for case in table_cases
        }
        table_labels_b = {
            case["case_id"]: labels_b[case["case_id"]] for case in table_cases
        }
        table_payload = {
            "n": len(table_cases),
            "kappa": kappa_by_table[table],
            "human_a_vs_verifier": _subset_stats_for_labels(
                table_cases, table_labels_a, "verifier_passed"
            ),
            "human_a_vs_expected": _subset_stats_for_labels(
                table_cases, table_labels_a, "expected_pass"
            ),
            "human_b_vs_verifier": _subset_stats_for_labels(
                table_cases, table_labels_b, "verifier_passed"
            ),
            "human_b_vs_expected": _subset_stats_for_labels(
                table_cases, table_labels_b, "expected_pass"
            ),
        }
        if adjudication_path is not None:
            table_labels_adjudicated = {
                case["case_id"]: consensus_labels[case["case_id"]]
                for case in table_cases
            }
            table_payload["adjudicated_vs_verifier"] = _subset_stats_for_labels(
                table_cases, table_labels_adjudicated, "verifier_passed"
            )
            table_payload["adjudicated_vs_expected"] = _subset_stats_for_labels(
                table_cases, table_labels_adjudicated, "expected_pass"
            )
        tables_payload[table] = table_payload

    result = dict(base)
    result.update(
        {
            "complete": True,
            "validation": validation,
            "n_completed": {
                "a": result_a["n_completed"],
                "b": result_b["n_completed"],
            },
            "n_missing": {
                "a": result_a["n_missing"],
                "b": result_b["n_missing"],
            },
            "missing_case_ids": [],
            "per_reviewer": {
                "a": {
                    "reviewer": reviewer_a,
                    "form": form_a_label,
                    "n_cases": result_a["n_cases"],
                    "n_completed": result_a["n_completed"],
                    "n_missing": result_a["n_missing"],
                    "complete": result_a["complete"],
                    "stats": result_a["stats"],
                    "gate": result_a["gate"],
                    "n_verifier_errors": len(result_a["verifier_errors"]),
                },
                "b": {
                    "reviewer": reviewer_b,
                    "form": form_b_label,
                    "n_cases": result_b["n_cases"],
                    "n_completed": result_b["n_completed"],
                    "n_missing": result_b["n_missing"],
                    "complete": result_b["complete"],
                    "stats": result_b["stats"],
                    "gate": result_b["gate"],
                    "n_verifier_errors": len(result_b["verifier_errors"]),
                },
            },
            "kappa": kappa_stats,
            "kappa_by_table": kappa_by_table,
            "human_human_disagreements": disagreements,
            "adjudicated": adjudicated_payload,
            "dual_gate": {
                "passed": dual_passed,
                "min_agreement": float(min_agreement),
                "min_table_b": float(min_table_b),
                "kill_threshold": float(kill_threshold),
                "min_kappa": float(min_kappa),
                "kappa_rule": kappa_rule,
                "unadjudicated": unadjudicated,
                "checks": {
                    "valid_forms": True,
                    "both_reviewers_pass": per_reviewer_passed,
                    "table_b": table_b_passed,
                    "kappa": kappa_passed,
                    "no_verifier_errors": verifier_error_free,
                    "no_unadjudicated_disagreements": not unadjudicated,
                },
                "failures": failures,
            },
            "unadjudicated": unadjudicated,
            "eligible_for_human_gate": bool(kind == "human" and dual_passed),
            "verifier_errors": verifier_errors,
            "tables": tables_payload,
        }
    )

    negative_kinds, has_negative_kind = _negative_kind_lookup(
        key, ordered_cases
    )
    if has_negative_kind:
        kind_order: list[str] = []
        kind_groups: dict[str, list[dict]] = {}
        for case in ordered_cases:
            kind_name = negative_kinds.get(case["case_id"])
            if kind_name is None:
                continue
            if kind_name not in kind_groups:
                kind_groups[kind_name] = []
                kind_order.append(kind_name)
            kind_groups[kind_name].append(case)
        by_negative_kind: dict[str, dict] = {}
        for kind_name in kind_order:
            entries = kind_groups[kind_name]
            expected_fail = [
                case for case in entries if not case["expected_pass"]
            ]
            group_errors = [
                case
                for case in entries
                if case["verifier_passed"] != case["expected_pass"]
            ]
            expected_fail_errors = [
                case for case in expected_fail if not case["verifier_passed"]
            ]
            group = {
                "n": len(entries),
                "expected_pass": len(entries) - len(expected_fail),
                "expected_fail": len(expected_fail),
                "verifier_errors": len(group_errors),
                "verifier_error_case_ids": [
                    case["case_id"] for case in group_errors
                ],
                "verifier_detection_rate": (
                    len(expected_fail_errors) / len(expected_fail)
                    if expected_fail
                    else None
                ),
                "human_a_vs_verifier": _subset_stats_for_labels(
                    entries, labels_a, "verifier_passed"
                ),
                "human_b_vs_verifier": _subset_stats_for_labels(
                    entries, labels_b, "verifier_passed"
                ),
            }
            if adjudication_path is not None:
                group["adjudicated_vs_verifier"] = _subset_stats_for_labels(
                    entries, consensus_labels, "verifier_passed"
                )
            by_negative_kind[kind_name] = group
        result["by_negative_kind"] = by_negative_kind

    return result, 0 if dual_passed else 1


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
    table_b_gate = (
        f"; table B >= {gate['min_table_b']:.0%}"
        if float(gate.get("min_table_b", 0.0)) > 0
        else ""
    )
    table_b_kill = (
        f"; table B < {gate['kill_threshold']:.0%}"
        if float(gate.get("min_table_b", 0.0)) > 0
        else ""
    )
    gate_label = "Gate" if is_human else "Diagnostic gate"
    lines += [
        f"- {gate_label} calculation: **{'PASS' if gate['passed'] else 'FAIL'}** "
        f"(table A human-vs-Verifier and human-vs-expected both >= "
        f"{gate['min_agreement']:.0%}{table_b_gate}; complete form; no Verifier error)",
        f"- Human-gate eligible: **{'YES' if result.get('eligible_for_human_gate') else 'NO'}**",
        f"- Kill criterion: **{'TRIGGERED' if gate['kill_criterion'] else 'not triggered'}** "
        f"(table A < {gate['kill_threshold']:.0%}{table_b_kill})",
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


def _fmt_stat(stat: dict | None) -> str:
    if not stat:
        return "n/a"
    if stat.get("rate") is None:
        return f"{stat.get('agree', 0)}/{stat.get('n', 0)} (n/a)"
    interval = stat.get("ci95") or [0.0, 0.0]
    return (
        f"{stat['agree']}/{stat['n']} = {stat['rate'] * 100:.1f}% "
        f"(Wilson 95% {interval[0] * 100:.1f}-{interval[1] * 100:.1f}%)"
    )


def _fmt_kappa(block: dict | None) -> str:
    if not block:
        return "n/a"
    kappa = block.get("kappa")
    kappa_text = "undefined" if kappa is None else f"{kappa:.3f}"
    observed = block.get("observed_agreement")
    expected = block.get("expected_agreement")
    observed_text = 0.0 if observed is None else observed
    expected_text = 0.0 if expected is None else expected
    interval = block.get("ci95")
    ci_text = (
        "n/a"
        if not interval
        else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
    )
    return (
        f"n={block.get('n', 0)}, observed={observed_text:.3f}, "
        f"expected={expected_text:.3f}, kappa={kappa_text}, "
        f"bootstrap 95% CI {ci_text}"
    )


def render_dual_markdown(result: dict) -> str:
    """Render the batch-2 dual-review report as Markdown."""
    is_human = result.get("kind", "human") == "human"
    gate = result.get("dual_gate") or {}
    reviewers = result.get("reviewers") or {}
    lines = [
        "# Dual human audit result" if is_human else "# Dual audit result (AI pre-audit)",
        "",
    ]
    if not is_human:
        lines += [
            "> **This is an AI pre-audit, not a human audit. It does not satisfy "
            "the M1 human gate.**",
            "",
        ]
    lines += [
        f"- Reviewer A: {reviewers.get('a', result.get('reviewer_a', ''))}",
        f"- Reviewer B: {reviewers.get('b', result.get('reviewer_b', ''))}",
        f"- Form A: {result.get('form_a', '')}",
        f"- Form B: {result.get('form_b', '')}",
        f"- Key: {result.get('key', '')}",
    ]
    if result.get("adjudication"):
        lines.append(f"- Adjudication: {result['adjudication']}")
    lines += [
        f"- Cases: {result.get('n_cases', 0)}; complete: "
        f"{result.get('complete', False)}",
        f"- Dual gate: **{'PASS' if gate.get('passed') else 'FAIL'}**",
        f"- Human-gate eligible: "
        f"**{'YES' if result.get('eligible_for_human_gate') else 'NO'}**",
        f"- Unadjudicated human-human disagreements: "
        f"**{'YES' if gate.get('unadjudicated') else 'NO'}**",
        f"- Kappa rule: {gate.get('kappa_rule') or 'n/a'} "
        f"(min kappa {gate.get('min_kappa', 0.60):.2f}; min agreement "
        f"{gate.get('min_agreement', 0.90):.2f})",
    ]

    failures = gate.get("failures") or []
    if failures:
        lines += ["", "## Gate failures", ""]
        lines += [f"- {item}" for item in failures]
    validation = result.get("validation") or {}
    if validation.get("errors"):
        lines += ["", "## Validation errors", ""]
        lines += [f"- {item}" for item in validation["errors"]]

    lines += ["", "## Per-reviewer agreement", ""]
    per_reviewer = result.get("per_reviewer") or {}
    if per_reviewer:
        lines += [
            "| reviewer | table A vs expected | table A vs Verifier | "
            "overall vs expected | overall vs Verifier | gate |",
            "|---|---|---|---|---|---|",
        ]
        for slot in ("a", "b"):
            entry = per_reviewer.get(slot) or {}
            stats = entry.get("stats") or {}
            gate_passed = bool((entry.get("gate") or {}).get("passed"))
            lines.append(
                f"| {entry.get('reviewer', slot)} | "
                f"{_fmt_stat(stats.get('table_a_expected'))} | "
                f"{_fmt_stat(stats.get('table_a_verifier'))} | "
                f"{_fmt_stat(stats.get('overall_expected'))} | "
                f"{_fmt_stat(stats.get('overall_verifier'))} | "
                f"{'PASS' if gate_passed else 'FAIL'} |"
            )
    else:
        lines.append("Not computed (invalid forms).")

    lines += ["", "## Inter-rater reliability (Cohen's kappa)", ""]
    lines.append(f"- Overall: {_fmt_kappa(result.get('kappa'))}")
    kappa_by_table = result.get("kappa_by_table") or {}
    if kappa_by_table:
        lines += [
            "",
            "| table | reliability |",
            "|---|---|",
        ]
        for table, block in kappa_by_table.items():
            lines.append(f"| {table} | {_fmt_kappa(block)} |")

    lines += ["", "## Human-human disagreements", ""]
    disagreements = result.get("human_human_disagreements") or []
    if disagreements:
        lines += [
            "| case | table | task | mutant | reviewer A | reviewer B | "
            "expected | Verifier |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in disagreements:
            lines.append(
                f"| {row['case_id']} | {row.get('table', '?')} | "
                f"{row.get('task_id', '')} | {row.get('mutant') or '-'} | "
                f"{row.get('reviewer_a', '')} | {row.get('reviewer_b', '')} | "
                f"{row.get('expected', '')} | {row.get('verifier', '')} |"
            )
    else:
        lines.append("None.")

    adjudicated = result.get("adjudicated") or {}
    if adjudicated:
        lines += [
            "",
            "## Adjudication",
            "",
            f"- Adjudicated cases: {adjudicated.get('n', 0)}",
            f"- Consensus vs Verifier: "
            f"{_fmt_stat(adjudicated.get('overall_verifier'))}",
            f"- Consensus vs expected: "
            f"{_fmt_stat(adjudicated.get('overall_expected'))}",
            f"- Disagreement cases vs Verifier: "
            f"{_fmt_stat(adjudicated.get('disagreements_verifier'))}",
            f"- Disagreement cases vs expected: "
            f"{_fmt_stat(adjudicated.get('disagreements_expected'))}",
        ]
        labels = adjudicated.get("labels") or {}
        if labels:
            lines += ["", "| case | adjudicated |", "|---|---|"]
            for case_id, label in labels.items():
                lines.append(f"| {case_id} | {label} |")

    lines += ["", "## Verifier errors on the audit fixtures", ""]
    verifier_errors = result.get("verifier_errors") or []
    if verifier_errors:
        lines += [
            "| case | table | task | mutant | expected | Verifier | failed layers |",
            "|---|---|---|---|---|---|---|",
        ]
        for case in verifier_errors:
            lines.append(
                f"| {case['case_id']} | {case.get('table', '?')} | "
                f"{case.get('task_id', '')} | {case.get('mutant') or '-'} | "
                f"{case.get('expected', '')} | {case.get('verifier', '')} | "
                f"{case.get('failed_layers', '-')} |"
            )
    else:
        lines.append("None.")

    negative_kinds = result.get("by_negative_kind")
    if negative_kinds is not None:
        lines += ["", "## By negative kind", ""]
        if negative_kinds:
            lines += [
                "| negative kind | n | expected fail | Verifier errors | "
                "detection rate | reviewer A vs Verifier | reviewer B vs Verifier |",
                "|---|---|---|---|---|---|---|",
            ]
            for kind_name, group in negative_kinds.items():
                detection = group.get("verifier_detection_rate")
                detection_text = (
                    "n/a" if detection is None else f"{detection * 100:.1f}%"
                )
                lines.append(
                    f"| {md_cell(kind_name)} | {group.get('n', 0)} | "
                    f"{group.get('expected_fail', 0)} | "
                    f"{group.get('verifier_errors', 0)} | {detection_text} | "
                    f"{_fmt_stat(group.get('human_a_vs_verifier'))} | "
                    f"{_fmt_stat(group.get('human_b_vs_verifier'))} |"
                )
        else:
            lines.append("None.")

    tables = result.get("tables") or {}
    if tables:
        lines += [
            "",
            "## Tables",
            "",
            "| table | n | reviewer A vs Verifier | reviewer B vs Verifier | kappa |",
            "|---|---|---|---|---|",
        ]
        for table, payload in tables.items():
            lines.append(
                f"| {table} | {payload.get('n', 0)} | "
                f"{_fmt_stat(payload.get('human_a_vs_verifier'))} | "
                f"{_fmt_stat(payload.get('human_b_vs_verifier'))} | "
                f"{_fmt_kappa(payload.get('kappa'))} |"
            )

    missing = result.get("missing_case_ids") or []
    if missing:
        lines += ["", "## Missing judgments", "", ", ".join(missing)]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form", default=str(FORM_PATH))
    parser.add_argument("--key", default=str(KEY_PATH))
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    parser.add_argument(
        "--basename",
        default=None,
        help=(
            "output file stem (default: human_audit_result for single review, "
            "human_audit_batch2_result for --dual)"
        ),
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
    parser.add_argument(
        "--min-table-b",
        type=float,
        default=None,
        help=(
            "minimum table B (hard-negative) agreement; dual default 0.90, "
            "single default 0 (diagnostic only)"
        ),
    )
    parser.add_argument("--kill-threshold", type=float, default=0.85)
    parser.add_argument("--form-a", default=None, help="blind form, reviewer A")
    parser.add_argument("--form-b", default=None, help="blind form, reviewer B")
    parser.add_argument("--reviewer-a", default="reviewer-a")
    parser.add_argument("--reviewer-b", default="reviewer-b")
    parser.add_argument(
        "--min-kappa",
        type=float,
        default=0.60,
        help="minimum Cohen's kappa for the dual gate (default: 0.60)",
    )
    parser.add_argument(
        "--adjudication",
        default=None,
        help="CSV with adjudicated labels for every human-human disagreement",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="score two independent reviewers (batch 2)",
    )
    args = parser.parse_args(argv)

    if args.dual or args.form_a is not None or args.form_b is not None:
        if not args.form_a or not args.form_b:
            print("error: dual scoring requires --form-a and --form-b")
            return 2
        out_dir = pathlib.Path(args.out_dir)
        min_table_b = 0.90 if args.min_table_b is None else args.min_table_b
        try:
            result, exit_code = score_dual_audit(
                args.form_a,
                args.form_b,
                args.key,
                args.reviewer_a,
                args.reviewer_b,
                min_agreement=args.min_agreement,
                kill_threshold=args.kill_threshold,
                min_kappa=args.min_kappa,
                min_table_b=min_table_b,
                adjudication_path=args.adjudication,
                kind=args.kind,
            )
        except AuditError as exc:
            print(f"error: {exc}")
            return 2
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: {exc}")
            return 2

        basename = args.basename or "human_audit_batch2_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{basename}.json"
        md_path = out_dir / f"{basename}.md"
        json_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_path.write_text(render_dual_markdown(result), encoding="utf-8")

        print(json.dumps(result["dual_gate"], ensure_ascii=False))
        print(f"kappa: {json.dumps(result.get('kappa'), ensure_ascii=False)}")
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        for error in (result.get("validation") or {}).get("errors", []):
            print(f"error: {error}")
        return exit_code

    basename = args.basename or "human_audit_result"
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
            min_table_b=(
                0.0 if args.min_table_b is None else args.min_table_b
            ),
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
    json_path = out_dir / f"{basename}.json"
    md_path = out_dir / f"{basename}.md"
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
