from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.train_sft_qlora import (  # noqa: E402
    build_features,
    compute_warmup_steps,
    content_hash,
    verify_attestation,
    verify_dataset,
    verify_module_audit,
)


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        self.last_kwargs = kwargs
        if kwargs.get("tokenize") is False:
            return "not-chatml"
        return {"input_ids": [10, 11, 12, 13], "assistant_masks": [0, 0, 1, 1]}


def _make_row(idx: int, *, review_status: str = "not_sampled", source_type: str = "model_generated", with_tool: bool = True) -> dict:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"q{idx}"}]
    if with_tool:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_batch_info", "arguments": '{"batch_id":"B-1"}'},
                        }
                    ],
                },
                {"role": "tool", "content": '{"status":"ok"}', "tool_call_id": "call_1"},
            ]
        )
    messages.append({"role": "assistant", "content": "ok"})
    return {
        "schema_version": "sft-v2",
        "sample_id": f"s-{idx}",
        "dataset_id": "pending",
        "task_id": f"T-{idx}",
        "template_group": "g1",
        "split": "train",
        "source_type": source_type,
        "review_status": review_status,
        "trace_hash": "a" * 64,
        "messages": messages,
    }


def _write_dataset(tmp: Path, rows: list[dict]) -> tuple[Path, str, str]:
    digest = content_hash(rows)
    did = f"sft-v1-{digest[:12]}"
    for r in rows:
        r["dataset_id"] = did
    jsonl = tmp / "data.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = tmp / "data.manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": did,
                "content_hash": digest,
                "n_samples": len(rows),
                "file": jsonl.name,
            }
        ),
        encoding="utf-8",
    )
    return manifest, did, digest


class TrainerGateTests(unittest.TestCase):
    def test_warmup_is_at_least_one_step(self):
        self.assertEqual(compute_warmup_steps(19, 0.03), 1)
        self.assertEqual(compute_warmup_steps(100, 0.03), 3)

    def test_gate_a_requires_dual_reviewers_kappa_agreement_and_manifest_hash(self):
        with patch("scripts.train_sft_qlora.Path.is_file", return_value=True), patch(
            "scripts.train_sft_qlora.load_json",
            return_value={
                "gate": "A",
                "status": "passed",
                "reviewers": [{"id": "r1"}],
                "date": "2026-12-24",
                "kappa": 0.50,
                "agreement_a": 0.85,
                "agreement_b": 0.92,
                "verifier_errors": 1,
            },
        ):
            _, errors = verify_attestation(Path("gate_a.json"), "A", None)
        self.assertTrue(any("at least 2" in e for e in errors))
        self.assertTrue(any("kappa" in e for e in errors))
        self.assertTrue(any("agreement_a" in e for e in errors))
        self.assertTrue(any("verifier_errors" in e for e in errors))
        self.assertTrue(any("manifest_hash" in e for e in errors))

    def test_gate_b_requires_dataset_binding_content_hash_zero_s0_s2_and_sample_rate(self):
        with patch("scripts.train_sft_qlora.Path.is_file", return_value=True), patch(
            "scripts.train_sft_qlora.load_json",
            return_value={
                "gate": "B",
                "status": "passed",
                "reviewers": [{"id": "r1"}],
                "date": "2026-12-24",
                "dataset_id": "other",
                "content_hash": "bad",
                "s0": 1,
                "s2": 0,
                "sampled_count": 10,
            },
        ):
            _, errors = verify_attestation(
                Path("gate_b.json"),
                "B",
                "sft-v1-abc",
                expected_content_hash="good",
                n_samples=300,
            )
        self.assertTrue(any("dataset_id" in e for e in errors))
        self.assertTrue(any("content_hash" in e for e in errors))
        self.assertTrue(any("s0 == 0" in e for e in errors))
        self.assertTrue(any("sampled_count" in e for e in errors))

    def test_formal_allows_10pct_sampled_batch_with_not_sampled_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rows = [
                _make_row(i, review_status="sampled_reviewed" if i < 30 else "not_sampled")
                for i in range(300)
            ]
            manifest, did, digest = _write_dataset(tmp, rows)
            gate_a = tmp / "gate_a.json"
            gate_a.write_text(
                json.dumps(
                    {
                        "gate": "A",
                        "status": "passed",
                        "reviewers": [{"id": "r1"}, {"id": "r2"}],
                        "date": "2026-12-24",
                        "kappa": 0.82,
                        "agreement_a": 0.95,
                        "agreement_b": 0.93,
                        "verifier_errors": 0,
                        "manifest_hash": "b" * 64,
                    }
                ),
                encoding="utf-8",
            )
            gate_b = tmp / "gate_b.json"
            gate_b.write_text(
                json.dumps(
                    {
                        "gate": "B",
                        "status": "passed",
                        "reviewers": [{"id": "r1"}],
                        "date": "2026-12-24",
                        "dataset_id": did,
                        "content_hash": digest,
                        "sampled_count": 30,
                        "s0": 0,
                        "s2": 0,
                    }
                ),
                encoding="utf-8",
            )
            audit = tmp / "audit.json"
            audit.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "model": "Qwen/Qwen3.5-9B",
                        "missing_targets": [],
                        "missing_layers": {},
                        "vision_hits": [],
                    }
                ),
                encoding="utf-8",
            )
            report = verify_dataset(
                manifest,
                kind="formal",
                max_micro_batches=None,
                gate_a_path=gate_a,
                gate_b_path=gate_b,
                module_audit_path=audit,
                config={
                    "model": "Qwen/Qwen3.5-9B",
                    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    "requires_module_audit": True,
                },
            )
            self.assertEqual(report["n_samples"], 300)

    def test_pst_requires_multistep_tool_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rows = [_make_row(0, review_status="reference", source_type="reference", with_tool=False)]
            manifest, _, _ = _write_dataset(tmp, rows)
            with self.assertRaises(SystemExit) as ctx:
                verify_dataset(
                    manifest,
                    kind="pst",
                    max_micro_batches=16,
                    gate_a_path=None,
                    gate_b_path=None,
                    module_audit_path=None,
                    config={"model": "Qwen/Qwen3.5-9B", "requires_module_audit": False},
                )
            self.assertIn("tool_call", str(ctx.exception))

    def test_module_audit_rejects_missing_targets_and_vision_lora_hits(self):
        with patch("scripts.train_sft_qlora.Path.is_file", return_value=True), patch(
            "scripts.train_sft_qlora.load_json",
            return_value={
                "ok": True,
                "model": "Qwen/Qwen3.5-27B",
                "missing_targets": ["in_proj_b"],
                "missing_layers": {},
                "vision_hits": [],
                "lora": {"ok": False, "vision_lora_hits": ["model.visual.out_proj"]},
            },
        ):
            _, errors = verify_module_audit(
                Path("audit.json"), {"model": "Qwen/Qwen3.5-27B"}
            )
        self.assertTrue(any("missing_targets" in error for error in errors))
        self.assertTrue(any("vision_lora_hits" in error for error in errors))

    def test_assistant_only_labels(self):
        row = {"messages": [{"role": "assistant", "content": "x"}], "tools": []}
        item = build_features(FakeTokenizer(), row, 128, allow_mask_fallback=False)
        self.assertEqual(item["input_ids"], [10, 11, 12, 13])
        self.assertEqual(item["labels"], [-100, -100, 12, 13])


if __name__ == "__main__":
    unittest.main()
