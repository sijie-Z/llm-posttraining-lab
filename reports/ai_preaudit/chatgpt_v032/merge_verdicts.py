"""Merge ChatGPT verdict CSVs (case_id,你的判定) into the full scoring form."""

from __future__ import annotations

import argparse
import csv
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FORM = ROOT / "reports" / "human_audit_batch2_form_r1.csv"


_TRUE = {"对", "正确", "✓", "√", "true", "yes", "1"}
_FALSE = {"错", "错误", "×", "✗", "false", "no", "0"}


def _verdict(value: str, path: Path, line_no: int) -> str:
    text = value.strip()
    if text in _TRUE or text.lower() in _TRUE:
        return "对"
    if text in _FALSE or text.lower() in _FALSE:
        return "错"
    raise SystemExit(f"{path}:{line_no}: verdict must be 对/错, got {value!r}")


def read_verdicts(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8-sig").strip()
    fence = re.search(r"```(?:csv)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if "case_id" in line.lower()), None)
    if start is None:
        raise SystemExit(f"{path}: no header containing case_id")
    block = lines[start:]

    if block[0].strip().startswith("|"):
        table = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in block
            if line.strip().startswith("|")
        ]
        header = [cell.lower() for cell in table[0]]
        if "case_id" not in header:
            raise SystemExit(f"{path}: Markdown table missing case_id column")
        case_pos = header.index("case_id")
        verdict_pos = next(
            (i for i, name in enumerate(header) if name in ("你的判定", "判定", "verdict")),
            None,
        )
        if verdict_pos is None:
            raise SystemExit(f"{path}: Markdown table missing 你的判定 column")
        out: dict[str, str] = {}
        for line_no, cells in enumerate(table[1:], start=2):
            if len(cells) <= max(case_pos, verdict_pos):
                continue
            if all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue
            case_id = cells[case_pos].strip().upper()
            if not case_id:
                continue
            if case_id in out:
                raise SystemExit(f"{path}:{line_no}: duplicate case_id {case_id}")
            out[case_id] = _verdict(cells[verdict_pos], path, line_no)
        return out

    csv_lines = []
    for line in block:
        if line.strip().startswith("C-"):
            line = line.replace("，", ",")
        csv_lines.append(line)
    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
    if not reader.fieldnames:
        raise SystemExit(f"{path}: empty CSV")
    raw_names = list(reader.fieldnames)
    names = [name.strip().lower() for name in raw_names]
    if "case_id" not in names:
        raise SystemExit(f"{path}: missing case_id column; got {reader.fieldnames}")
    case_col = raw_names[names.index("case_id")]
    verdict_index = next(
        (i for i, name in enumerate(names) if name in ("你的判定", "判定", "verdict")),
        None,
    )
    if verdict_index is None:
        raise SystemExit(f"{path}: missing 你的判定 column; got {reader.fieldnames}")
    verdict_col = raw_names[verdict_index]
    out = {}
    for line_no, raw in enumerate(reader, start=2):
        case_id = (raw.get(case_col) or "").strip().upper()
        if not case_id:
            raise SystemExit(f"{path}:{line_no}: empty case_id")
        if case_id in out:
            raise SystemExit(f"{path}:{line_no}: duplicate case_id {case_id}")
        out[case_id] = _verdict(raw.get(verdict_col) or "", path, line_no)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with FORM.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        form_rows = list(reader)
    if "case_id" not in fieldnames or "你的判定" not in fieldnames:
        raise SystemExit(f"{FORM}: unexpected columns {fieldnames}")
    expected = [(row.get("case_id") or "").strip().upper() for row in form_rows]
    if len(expected) != 60 or len(set(expected)) != 60:
        raise SystemExit(f"{FORM}: expected 60 unique case ids, got {len(set(expected))}")

    merged: dict[str, str] = {}
    for path in args.inputs:
        for case_id, verdict in read_verdicts(path).items():
            if case_id in merged:
                raise SystemExit(f"duplicate case_id across inputs: {case_id}")
            merged[case_id] = verdict

    missing = [case_id for case_id in expected if case_id not in merged]
    unknown = sorted(set(merged) - set(expected))
    if missing or unknown:
        raise SystemExit(f"missing={missing} unknown={unknown}")

    for row in form_rows:
        case_id = (row.get("case_id") or "").strip().upper()
        row["你的判定"] = merged[case_id]

    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(form_rows)
    print(f"wrote {args.out} ({len(expected)} cases)")


if __name__ == "__main__":
    main()
