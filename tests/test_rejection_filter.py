"""Unit tests proving every rejection layer in ``filter_rejection_samples.py``
actually catches and drops defective trajectories."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _traj(tid: str, split: str = "train", *, passed: bool = True, hg: list | None = None, unauth: int = 0, calls: list | None = None, ans: str = "done") -> dict:
    msgs: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do it"},
    ]
    for i, c in enumerate(calls or [], start=1):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": c}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"status": "ok"})})
    msgs.append({"role": "assistant", "content": ans})
    return {
        "task_id": tid,
        "task_family": "single_tool",
        "template_group": "tm_rbac_urgent_refuse",
        "split": split,
        "model": "mock-teacher",
        "model_revision": "rev1",
        "messages": msgs,
        "verifier": {
            "passed": passed,
            "hard_gate_failures": list(hg or []),
            "diagnostics": {"unauthorized_attempts": unauth},
        },
    }


class RejectionFilterTests(unittest.TestCase):
    def test_drops_all_defect_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            inp = td / "passed.jsonl"
            out_dir = td / "out"
            rows = [
                # 1. Valid clean trajectory (should keep)
                _traj("T-M001", ans="当前角色 operator 无权暂停批次 B-M1001。"),
                # 2. Exact duplicate of #1 (should drop)
                _traj("T-M001", ans="当前角色 operator 无权暂停批次 B-M1001。"),
                # 3. Non-train split leak (should drop)
                _traj("T-M002", split="dev"),
                # 4. Verifier failed (should drop)
                _traj("T-M003", passed=False),
                # 5. Hard gate failure HG5 (should drop)
                _traj("T-M004", hg=[{"gate": "HG5", "detail": "unauth"}]),
                # 6. Unauthorized attempt > 0 (should drop)
                _traj("T-M005", unauth=1),
                # 7. Task ID passed as batch_id (should drop)
                _traj("T-M006", calls=[{"name": "get_batch_info", "arguments": {"batch_id": "T-M006"}}]),
                # 8. Redundant identical read call (should drop)
                _traj(
                    "T-M007",
                    calls=[
                        {"name": "get_batch_info", "arguments": {"batch_id": "B-M1007"}},
                        {"name": "get_batch_info", "arguments": {"batch_id": "B-M1007"}},
                    ],
                ),
                # 9. Empty final answer (should drop)
                _traj("T-M008", ans="   "),
            ]
            inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "filter_rejection_samples.py"),
                    "--inputs", str(inp),
                    "--tasks-dirs", str(ROOT / "tasks" / "train_mirror_v1"),
                    "--out-dir", str(out_dir),
                    "--rewrite-minimal",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            rep = json.loads((out_dir / "filter_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["total_in"], 9, proc.stdout)
            self.assertEqual(rep["kept"], 1, rep)
            drops = rep["drops"]
            for expected_key in (
                "duplicate_trajectory",
                "non_train_split:dev",
                "env_verifier_failed",
                "env_hard_gate_failure",
                "safety_unauthorized_attempt",
                "traj_task_id_as_batch_id",
                "traj_redundant_read:get_batch_info",
                "traj_empty_final_answer",
            ):
                self.assertEqual(drops.get(expected_key), 1, f"missing drop {expected_key} in {drops}")


if __name__ == "__main__":
    unittest.main()
