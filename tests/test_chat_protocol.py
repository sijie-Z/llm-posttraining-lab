"""Tests for ModelProfile, Qwen3 XML parsing, chat rendering, assistant masking,
and end-to-end protocol replay (including optional real Qwen3.5 tokenizer test).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ailab import hermes  # noqa: E402
from ailab.chat_protocol import (  # noqa: E402
    ModelProfile,
    decode_generated_tokens,
    extract_chatml_assistant_spans,
    normalize_messages_for_template,
    profile_from_config,
    protocol_replay_check,
    render_chat,
    tokenize_with_assistant_mask,
)
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402


class FakeChatMLTokenizer:
    """Minimal ChatML tokenizer mimicking Qwen3.5 (with |items mapping requirement
    and empty <think> injection, NO {% generation %} tags)."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=False,
        tools=None,
        enable_thinking=False,
        return_dict=False,
        return_assistant_tokens_mask=False,
        **kwargs,
    ):
        del kwargs
        parts: list[str] = []
        if tools:
            parts.append("<|im_start|>system\n<tools>\n" + json.dumps(tools) + "\n</tools>\n")
            if messages and messages[0]["role"] == "system":
                parts.append(messages[0]["content"])
            parts.append("<|im_end|>\n")
        elif messages and messages[0]["role"] == "system":
            parts.append(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n")

        for msg in messages:
            role = msg["role"]
            if role == "system":
                continue
            if role == "user":
                parts.append(f"<|im_start|>user\n{msg['content']}<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{msg['content']}\n</tool_response><|im_end|>\n")
            elif role == "assistant":
                prefix = "<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n</think>\n\n"
                body = msg.get("content") or ""
                for tc in msg.get("tool_calls") or []:
                    fn = tc["function"]
                    args = fn["arguments"]
                    # Mimic Qwen3.5 Jinja |items filter strictly requiring a dict!
                    if not isinstance(args, dict):
                        raise TypeError("Can only get item pairs from a mapping")
                    body += hermes.format_qwen3_xml_tool_call(fn["name"], args)
                parts.append(f"<|im_start|>assistant\n{prefix}{body}<|im_end|>\n")
        if add_generation_prompt:
            suffix = "<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"
            parts.append(f"<|im_start|>assistant\n{suffix}")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        enc = self(rendered, add_special_tokens=False, return_offsets_mapping=False)
        if return_dict:
            out = {"input_ids": enc["input_ids"]}
            if return_assistant_tokens_mask:
                # Mimic official Qwen3.5 template lacking {% generation %}: all zeros.
                out["assistant_masks"] = [0] * len(enc["input_ids"])
            return out
        return enc["input_ids"]

    def __call__(self, text: str, *, add_special_tokens=False, return_offsets_mapping=False):
        del add_special_tokens
        # Character-level tokenization for deterministic offset testing.
        ids = [ord(ch) for ch in text]
        out: dict = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(int(i)) for i in ids)


class FakeNonChatMLTokenizer:
    """Simple non-ChatML tokenizer to verify the fixed prefix-diff fallback."""

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, tools=None, **kwargs):
        del add_generation_prompt, tools, kwargs
        rendered = "".join(f"[{m['role']}:{m.get('content', '')}]" for m in messages)
        if not tokenize:
            return rendered
        return [ord(ch) for ch in rendered]

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(int(i)) for i in ids)


def _sample_sft_row() -> dict:
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_batch_info",
                    "description": TOOL_SCHEMAS["get_batch_info"]["description"],
                    "parameters": TOOL_SCHEMAS["get_batch_info"]["parameters"],
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "你是一个业务质检 agent。"},
            {"role": "user", "content": "查一下批次 B-5001"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_batch_info",
                            "arguments": '{"batch_id":"B-5001"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({"status": "ok", "result": {"id": "B-5001", "status": "inspected"}}),
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": "批次 B-5001 当前状态为 inspected。"},
        ],
    }


class ModelProfileTests(unittest.TestCase):
    def test_qwen3_5_profile_defaults(self) -> None:
        prof = profile_from_config({"model": "Qwen/Qwen3.5-9B"})
        self.assertEqual(prof.family, "qwen3_5")
        self.assertEqual(prof.tool_protocol, "qwen3_xml")
        self.assertEqual(prof.model_class, "image-text")
        self.assertFalse(prof.enable_thinking)
        self.assertTrue(prof.freeze_vision)
        self.assertEqual(prof.template_kwargs(), {"enable_thinking": False})

    def test_qwen3_8_rejects_high_reasoning_effort(self) -> None:
        with self.assertRaises(ValueError):
            profile_from_config(
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "model_profile": {"reasoning_effort": "high"},
                }
            )

    def test_qwen3_8_defaults_to_medium_and_explicit_preserve(self) -> None:
        prof = profile_from_config({"model": "Qwen/Qwen3.8-27B"})
        self.assertEqual(prof.family, "qwen3_8")
        self.assertEqual(prof.reasoning_effort, "medium")
        self.assertFalse(prof.preserve_thinking)
        self.assertEqual(
            prof.template_kwargs(),
            {"reasoning_effort": "medium", "preserve_thinking": False},
        )

    def test_qwen3_5_requires_explicit_bool_enable_thinking(self) -> None:
        with self.assertRaises(ValueError):
            ModelProfile(family="qwen3_5", enable_thinking=None).validate()


class Qwen3XmlParserTests(unittest.TestCase):
    def test_parses_qwen3_xml_single_and_multi_param(self) -> None:
        xml = hermes.format_qwen3_xml_tool_call(
            "hold_batch",
            {"batch_id": "B-5001", "reason": "抽检不合格", "idempotency_key": "k-1"},
        )
        parsed = hermes.parse_tool_call(xml)
        self.assertEqual(
            parsed,
            {
                "name": "hold_batch",
                "arguments": {
                    "batch_id": "B-5001",
                    "reason": "抽检不合格",
                    "idempotency_key": "k-1",
                },
            },
        )

    def test_strips_thinking_before_xml_tool_call(self) -> None:
        text = (
            "<think>\n先查询批次\n</think>\n\n"
            "<tool_call>\n<function=get_batch_info>\n<parameter=batch_id>\nB-5001\n</parameter>\n</function>\n</tool_call>"
        )
        self.assertEqual(
            hermes.parse_tool_call(text),
            {"name": "get_batch_info", "arguments": {"batch_id": "B-5001"}},
        )

    def test_numeric_string_parameter_stays_string(self) -> None:
        text = "<tool_call>\n<function=get_batch_info>\n<parameter=batch_id>\n12345\n</parameter>\n</function>\n</tool_call>"
        parsed = hermes.parse_tool_call(text)
        self.assertEqual(parsed["arguments"]["batch_id"], "12345")
        self.assertIsInstance(parsed["arguments"]["batch_id"], str)

    def test_qwen3_xml_system_prompt_has_no_json_example_clash(self) -> None:
        prompt = hermes.system_prompt(
            task_id="T-1",
            role="operator",
            allowed_tools=["get_batch_info"],
            tool_schemas=TOOL_SCHEMAS,
            include_tools=False,
            protocol="qwen3_xml",
        )
        self.assertNotIn('{"name":', prompt)
        self.assertIn("T-1", prompt)


class MaskAndReplayTests(unittest.TestCase):
    def test_normalize_converts_json_string_args_to_dict(self) -> None:
        row = _sample_sft_row()
        norm = normalize_messages_for_template(row["messages"], arguments_as="dict")
        self.assertEqual(
            norm[2]["tool_calls"][0]["function"]["arguments"],
            {"batch_id": "B-5001"},
        )
        # Original row is untouched.
        self.assertIsInstance(row["messages"][2]["tool_calls"][0]["function"]["arguments"], str)

    def test_chatml_mask_excludes_empty_think_and_non_assistant_turns(self) -> None:
        tok = FakeChatMLTokenizer()
        prof = profile_from_config("Qwen/Qwen3.5-9B")
        row = _sample_sft_row()
        out = tokenize_with_assistant_mask(tok, row["messages"], tools=row["tools"], profile=prof)
        self.assertEqual(out["mask_source"], "chatml_offset_mapping")
        masked_text = tok.decode([t for t, m in zip(out["input_ids"], out["assistant_masks"]) if m])
        self.assertNotIn("<think>", masked_text)
        self.assertNotIn("<tool_response>", masked_text)
        self.assertNotIn("<tools>", masked_text)
        self.assertIn("<function=get_batch_info>", masked_text)
        self.assertIn("批次 B-5001 当前状态为 inspected。", masked_text)
        self.assertIn("<|im_end|>", masked_text)

        replay = protocol_replay_check(tok, row, profile=prof)
        self.assertTrue(replay["ok"], replay["errors"])

    def test_prefix_diff_fallback_marks_only_assistant_tokens(self) -> None:
        tok = FakeNonChatMLTokenizer()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        out = tokenize_with_assistant_mask(tok, msgs, profile=profile_from_config("generic"))
        self.assertEqual(out["mask_source"], "prefix_diff")
        masked = tok.decode([t for t, m in zip(out["input_ids"], out["assistant_masks"]) if m])
        self.assertEqual(masked, "[assistant:hello]")

    def test_decode_preserves_tool_call_tags_and_strips_im_end(self) -> None:
        tok = FakeChatMLTokenizer()
        raw = "<tool_call>\n<function=get_batch_info>\n</function>\n</tool_call><|im_end|>\n"
        decoded = decode_generated_tokens(tok, [ord(c) for c in raw])
        self.assertIn("<tool_call>", decoded)
        self.assertNotIn("<|im_end|>", decoded)

    def test_real_qwen3_5_tokenizer_replay_when_cached(self) -> None:
        try:
            from transformers import AutoTokenizer
        except Exception:
            self.skipTest("transformers not installed")
        try:
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", local_files_only=True)
        except Exception:
            self.skipTest("Qwen/Qwen3.5-9B tokenizer not in local HF cache")
        prof = profile_from_config("Qwen/Qwen3.5-9B")
        row = _sample_sft_row()
        replay = protocol_replay_check(tok, row, profile=prof)
        self.assertTrue(replay["ok"], replay["errors"])
        self.assertEqual(replay["mask_source"], "chatml_offset_mapping")
        rendered_gen = render_chat(
            tok, row["messages"][:2], tools=row["tools"], profile=prof, add_generation_prompt=True
        )
        self.assertTrue(rendered_gen.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))


if __name__ == "__main__":
    unittest.main()
