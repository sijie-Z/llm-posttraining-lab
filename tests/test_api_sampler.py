"""Unit tests for scripts/sample_trajectories_api.py using a local mock HTTP server."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sample_trajectories_api as api_mod  # noqa: E402
import filter_rejection_samples as filt_mod  # noqa: E402


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    seen_payloads: list[dict] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.seen_payloads.append(payload)
        msgs = payload.get("messages") or []
        has_tool_reply = any(m.get("role") == "tool" for m in msgs)
        if not has_tool_reply:
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_mock_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_batch_info",
                                        "arguments": json.dumps({"batch_id": "B-3001"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20},
            }
        else:
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "批次 B-3001 状态已查询完成。",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 15},
            }
        body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestSampleTrajectoriesAPI(unittest.TestCase):
    def test_normalize_messages_serializes_arguments_to_json_string(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_batch_info", "arguments": {"batch_id": "B-1"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"ok"}'},
        ]
        norm = api_mod._normalize_messages_for_openai(msgs)
        self.assertIsInstance(norm[2]["tool_calls"][0]["function"]["arguments"], str)
        self.assertEqual(json.loads(norm[2]["tool_calls"][0]["function"]["arguments"]), {"batch_id": "B-1"})
        self.assertEqual(norm[3]["tool_call_id"], "call_1")

    def test_mock_server_end_to_end_and_filter_compatible(self) -> None:
        _MockOpenAIHandler.seen_payloads = []
        server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "raw"
                rc = api_mod.main(
                    [
                        "--api-base",
                        f"http://127.0.0.1:{port}/v1",
                        "--allow-empty-key",
                        "--model",
                        "mock-teacher",
                        "--tasks-dir",
                        str(ROOT / "tasks" / "train_balanced_v3"),
                        "--manifest",
                        str(ROOT / "tasks" / "train_balanced_v3" / "manifest.json"),
                        "--split",
                        "train",
                        "--limit",
                        "1",
                        "--attempts",
                        "1",
                        "--workers",
                        "1",
                        "--out",
                        str(out_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((out_dir / "attempts.jsonl").is_file())
                self.assertTrue((out_dir / "summary.json").is_file())
                self.assertGreaterEqual(len(_MockOpenAIHandler.seen_payloads), 2)
                # Ensure second turn sent stringified arguments inside assistant.tool_calls.
                turn2_msgs = _MockOpenAIHandler.seen_payloads[1]["messages"]
                asst_tc = [m for m in turn2_msgs if m.get("role") == "assistant" and m.get("tool_calls")]
                self.assertTrue(asst_tc)
                self.assertIsInstance(asst_tc[0]["tool_calls"][0]["function"]["arguments"], str)
                # Verify filter_rejection_samples parses emitted rows cleanly.
                attempts = filt_mod._load_jsonl(out_dir / "attempts.jsonl")
                self.assertEqual(len(attempts), 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
