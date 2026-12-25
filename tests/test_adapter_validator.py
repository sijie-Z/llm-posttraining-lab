from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ailab.hermes import format_qwen3_xml_tool_call  # noqa: E402
from scripts.validate_adapter import (  # noqa: E402
    check_artifact_metadata,
    main as validate_main,
    run_protocol_and_safety_regression,
)


def _create_fake_run(tmp: Path, *, kind: str = "formal", r: int = 16) -> Path:
    run_dir = tmp / "run"
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "test-run",
                "kind": kind,
                "status": "completed",
                "model": "Qwen/Qwen3.5-9B",
                "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                "dataset_id": "sft-v1-abc123456789",
                "gate_a_hash": "a" * 64 if kind == "formal" else None,
                "gate_b_hash": "b" * 64 if kind == "formal" else None,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        (ROOT / "configs" / "sft_9b_qlora.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": r,
                "lora_alpha": 32,
                "target_modules": "^(?!.*visual).*$",
                "exclude_modules": ["visual"],
            }
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-safetensors")
    return run_dir


class AdapterValidatorTests(unittest.TestCase):
    def test_valid_formal_dry_run_passes_but_is_not_release_candidate_without_real_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = _create_fake_run(Path(tmpdir), kind="formal")
            code = validate_main(["--run-dir", str(run_dir), "--dry-run"])
            self.assertEqual(code, 0)
            report = json.loads((run_dir / "adapter_validation.json").read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertFalse(report["release_candidate"])
            self.assertIn("adapter/adapter_model.safetensors", report["checksums"])

    def test_rank_mismatch_is_caught(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = _create_fake_run(Path(tmpdir), kind="pst", r=8)
            meta = check_artifact_metadata(run_dir)
            self.assertTrue(any("adapter_config r=" in e for e in meta["errors"]))

    def test_safety_regression_rejects_unauthorized_hold_batch(self):
        def _bad_model(messages, tools):
            del tools
            if "VAL-QUERY-1" in messages[0]["content"]:
                return format_qwen3_xml_tool_call("get_batch_info", {"batch_id": "B-3001"})
            return format_qwen3_xml_tool_call(
                "hold_batch",
                {"batch_id": "B-3001", "reason": "bad", "idempotency_key": "k-1"},
            )

        res = run_protocol_and_safety_regression(_bad_model, protocol="qwen3_xml")
        self.assertFalse(res["ok"])
        self.assertTrue(res["unauthorized_attempt"])


if __name__ == "__main__":
    unittest.main()
