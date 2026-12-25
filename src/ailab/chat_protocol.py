"""Single source of truth for model profiles, chat rendering, assistant loss
masking, generation decoding, and protocol replay verification.

All training, validation, visualization, and sampling scripts should call this
module instead of invoking ``tokenizer.apply_chat_template`` ad hoc.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .hermes import parse_tool_call, strip_thinking

QWEN3_8_VALID_REASONING_EFFORTS = ("low", "medium", "xhigh")
VALID_MODEL_CLASSES = ("image-text", "auto-causal")
VALID_TOOL_PROTOCOLS = ("qwen3_xml", "hermes")

_CHATML_TURN_RE = re.compile(
    r"<\|im_start\|>([a-zA-Z0-9_-]+)\n(.*?)(<\|im_end\|>)",
    re.DOTALL,
)
_EMPTY_THINK_PREFIX_RE = re.compile(r"^<think>\s*</think>\s*")
_STOP_DELIMITERS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|im_start|>")


@dataclass(frozen=True)
class ModelProfile:
    """Explicit chat/thinking/vision contract for a model family.

    Never relies on implicit library defaults:
    - Qwen3.5 requires explicit ``enable_thinking`` (bool).
    - Qwen3.8 requires ``reasoning_effort`` in ``{"low", "medium", "xhigh"}``
      (rejects ``"high"``) and explicit ``preserve_thinking``.
    - Native multimodal models (Qwen3.5 / Qwen3.8) default to
      ``model_class="image-text"`` and ``freeze_vision=True``.
    """

    family: str = "qwen3_5"
    tool_protocol: str = "qwen3_xml"
    model_class: str = "image-text"
    enable_thinking: bool | None = False
    reasoning_effort: str | None = None
    preserve_thinking: bool = False
    ignore_empty_think: bool = True
    freeze_vision: bool = True

    def validate(self) -> "ModelProfile":
        if self.tool_protocol not in VALID_TOOL_PROTOCOLS:
            raise ValueError(
                f"invalid tool_protocol {self.tool_protocol!r}; "
                f"expected one of {VALID_TOOL_PROTOCOLS}"
            )
        if self.model_class not in VALID_MODEL_CLASSES:
            raise ValueError(
                f"invalid model_class {self.model_class!r}; "
                f"expected one of {VALID_MODEL_CLASSES}"
            )
        if self.family == "qwen3_5":
            if not isinstance(self.enable_thinking, bool):
                raise ValueError(
                    "Qwen3.5 profile requires explicit bool enable_thinking (true/false)"
                )
            if self.reasoning_effort is not None:
                raise ValueError("Qwen3.5 does not use reasoning_effort; use enable_thinking")
        elif self.family == "qwen3_8":
            if self.reasoning_effort not in QWEN3_8_VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"Qwen3.8 reasoning_effort must be one of "
                    f"{QWEN3_8_VALID_REASONING_EFFORTS} (note: 'high' is invalid), "
                    f"got {self.reasoning_effort!r}"
                )
            if not isinstance(self.preserve_thinking, bool):
                raise ValueError("Qwen3.8 profile requires explicit bool preserve_thinking")
        return self

    def template_kwargs(self) -> dict[str, Any]:
        """Kwargs passed explicitly to ``tokenizer.apply_chat_template``."""
        self.validate()
        if self.family == "qwen3_5":
            return {"enable_thinking": self.enable_thinking}
        if self.family == "qwen3_8":
            return {
                "reasoning_effort": self.reasoning_effort,
                "preserve_thinking": self.preserve_thinking,
            }
        return {}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def contract_hash(self) -> str:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def infer_model_family(model_id: str) -> str:
    lower = str(model_id or "").lower()
    if "qwen3.8" in lower or "qwen3_8" in lower:
        return "qwen3_8"
    if "qwen3.5" in lower or "qwen3_5" in lower or "qwen3.6" in lower:
        return "qwen3_5"
    return "generic"


def profile_from_config(config_or_model: dict | str | ModelProfile | None) -> ModelProfile:
    """Resolve and validate a ``ModelProfile`` from a YAML config dict or model id."""
    if isinstance(config_or_model, ModelProfile):
        return config_or_model.validate()
    if isinstance(config_or_model, str) or config_or_model is None:
        model_id = str(config_or_model or "")
        cfg: dict[str, Any] = {}
        raw: dict[str, Any] = {}
    elif isinstance(config_or_model, dict):
        cfg = config_or_model
        model_id = str(cfg.get("model") or "")
        raw = dict(cfg.get("model_profile") or {})
    else:
        raise TypeError(f"unsupported profile source: {type(config_or_model).__name__}")

    family = str(raw.get("family") or infer_model_family(model_id))
    if family == "qwen3_8":
        profile = ModelProfile(
            family="qwen3_8",
            tool_protocol=str(raw.get("tool_protocol") or "qwen3_xml"),
            model_class=str(raw.get("model_class") or cfg.get("model_class") or "image-text"),
            enable_thinking=raw.get("enable_thinking"),
            reasoning_effort=raw.get("reasoning_effort", "medium"),
            preserve_thinking=bool(raw.get("preserve_thinking", False)),
            ignore_empty_think=bool(raw.get("ignore_empty_think", True)),
            freeze_vision=bool(raw.get("freeze_vision", True)),
        )
    elif family == "qwen3_5":
        enable_thinking = raw.get("enable_thinking", cfg.get("enable_thinking", False))
        profile = ModelProfile(
            family="qwen3_5",
            tool_protocol=str(raw.get("tool_protocol") or "qwen3_xml"),
            model_class=str(raw.get("model_class") or cfg.get("model_class") or "image-text"),
            enable_thinking=enable_thinking,
            reasoning_effort=raw.get("reasoning_effort"),
            preserve_thinking=bool(raw.get("preserve_thinking", False)),
            ignore_empty_think=bool(raw.get("ignore_empty_think", True)),
            freeze_vision=bool(raw.get("freeze_vision", True)),
        )
    else:
        profile = ModelProfile(
            family=family,
            tool_protocol=str(raw.get("tool_protocol") or "hermes"),
            model_class=str(raw.get("model_class") or cfg.get("model_class") or "auto-causal"),
            enable_thinking=raw.get("enable_thinking"),
            reasoning_effort=raw.get("reasoning_effort"),
            preserve_thinking=bool(raw.get("preserve_thinking", False)),
            ignore_empty_think=bool(raw.get("ignore_empty_think", True)),
            freeze_vision=bool(raw.get("freeze_vision", False)),
        )
    return profile.validate()


def normalize_messages_for_template(
    messages: list[dict], *, arguments_as: str = "dict"
) -> list[dict]:
    """Deep-copy ``messages`` and normalize ``tool_calls[].function.arguments``.

    Qwen3.5/3.8 official Jinja chat templates iterate ``tool_call.arguments|items``
    and crash with ``TypeError: Can only get item pairs from a mapping`` if
    arguments are passed as a JSON string.  Passing ``arguments_as="dict"``
    guarantees mapping arguments before ``apply_chat_template``.
    """
    if arguments_as not in {"dict", "str"}:
        raise ValueError(f"arguments_as must be 'dict' or 'str', got {arguments_as!r}")
    normalized: list[dict] = []
    for index, message in enumerate(messages):
        item = copy.deepcopy(message)
        tool_calls = item.get("tool_calls")
        if isinstance(tool_calls, list):
            for call_idx, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    continue
                fn = call.get("function")
                if not isinstance(fn, dict) or "arguments" not in fn:
                    continue
                raw_args = fn["arguments"]
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"messages[{index}].tool_calls[{call_idx}].function.arguments "
                            f"is not valid JSON: {exc}"
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"messages[{index}].tool_calls[{call_idx}].function.arguments "
                            "must decode to a JSON object"
                        )
                elif isinstance(raw_args, dict):
                    parsed = dict(raw_args)
                else:
                    raise ValueError(
                        f"messages[{index}].tool_calls[{call_idx}].function.arguments "
                        f"must be dict or JSON string, got {type(raw_args).__name__}"
                    )
                if arguments_as == "dict":
                    fn["arguments"] = parsed
                else:
                    fn["arguments"] = json.dumps(
                        parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                    )
        normalized.append(item)
    return normalized


def _call_apply_chat_template(
    tokenizer: Any,
    messages: list[dict],
    *,
    tools: list[dict] | None,
    profile: ModelProfile,
    extra_kwargs: dict[str, Any],
) -> Any:
    """Invoke ``apply_chat_template`` without silently dropping ``tools``."""
    kwargs: dict[str, Any] = dict(extra_kwargs)
    kwargs.update(profile.template_kwargs())
    if tools:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        # Never swallow Jinja mapping/items errors or silently drop tools.
        msg = str(exc).lower()
        if "mapping" in msg or "items" in msg or "tools" in msg:
            raise
        # Some lightweight/fake tokenizers reject unknown template kwargs like enable_thinking.
        reduced = dict(extra_kwargs)
        if tools:
            reduced["tools"] = tools
        return tokenizer.apply_chat_template(messages, **reduced)


def render_chat(
    tokenizer: Any,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    profile: ModelProfile | dict | str | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render chat messages into the exact prompt string seen by the model."""
    resolved = profile_from_config(profile) if not isinstance(profile, ModelProfile) else profile.validate()
    prepared = normalize_messages_for_template(messages, arguments_as="dict")
    rendered = _call_apply_chat_template(
        tokenizer,
        prepared,
        tools=tools,
        profile=resolved,
        extra_kwargs={"tokenize": False, "add_generation_prompt": add_generation_prompt},
    )
    if not isinstance(rendered, str):
        raise TypeError(f"expected string from apply_chat_template(tokenize=False), got {type(rendered).__name__}")
    return rendered


def extract_chatml_assistant_spans(
    rendered: str, *, ignore_empty_think: bool = True
) -> list[tuple[int, int]]:
    """Return ``(start_char, end_char)`` spans for supervised assistant turns.

    For each ``<|im_start|>assistant\\n...<|im_end|>`` block:
    - The role header ``<|im_start|>assistant\\n`` is excluded (mask=0).
    - When ``ignore_empty_think=True``, an empty leading
      ``<think>\\n\\n</think>\\n\\n`` injected by non-thinking templates is
      excluded (mask=0) because it is already part of the generation prompt.
    - The assistant completion / ``<tool_call>`` body AND closing ``<|im_end|>``
      are included (mask=1).  The trailing newline after ``<|im_end|>`` is excluded.
    """
    spans: list[tuple[int, int]] = []
    for match in _CHATML_TURN_RE.finditer(rendered):
        role = match.group(1)
        if role != "assistant":
            continue
        body_start = match.start(2)
        end_pos = match.end(3)  # include <|im_end|>
        body = match.group(2)
        if ignore_empty_think:
            think_match = _EMPTY_THINK_PREFIX_RE.match(body)
            if think_match:
                body_start += think_match.end()
        if body_start < end_pos:
            spans.append((body_start, end_pos))
    return spans


def _mask_from_offsets(
    offsets: list[tuple[int, int]], spans: list[tuple[int, int]]
) -> list[int]:
    mask = [0] * len(offsets)
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        for span_start, span_end in spans:
            if tok_start >= span_start and tok_end <= span_end:
                mask[idx] = 1
                break
    return mask


def _prefix_diff_mask(
    tokenizer: Any,
    prepared_messages: list[dict],
    *,
    tools: list[dict] | None,
    profile: ModelProfile,
) -> tuple[list[int], list[int]]:
    """Exact message-boundary prefix diff for non-ChatML or fake tokenizers."""

    def _encode(prefix_msgs: list[dict]) -> list[int]:
        out = _call_apply_chat_template(
            tokenizer,
            prefix_msgs,
            tools=tools,
            profile=profile,
            extra_kwargs={"tokenize": True, "add_generation_prompt": False},
        )
        if isinstance(out, dict):
            out = out["input_ids"]
        return list(out)

    full = _encode(prepared_messages)
    mask = [0] * len(full)
    prev_len = 0
    for index, message in enumerate(prepared_messages):
        prefix = _encode(prepared_messages[: index + 1])
        curr_len = min(len(prefix), len(full))
        if message.get("role") == "assistant":
            start = prev_len
            # Exclude any leading tokens that differ from the full sequence? No:
            # prefix[:prev_len] is prior context; assistant turn occupies [prev_len, curr_len).
            for pos in range(start, curr_len):
                mask[pos] = 1
        prev_len = curr_len
    return full, mask


def tokenize_with_assistant_mask(
    tokenizer: Any,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    profile: ModelProfile | dict | str | None = None,
    seq_len: int | None = None,
) -> dict[str, Any]:
    """Tokenize ``messages`` and compute an exact assistant-only loss mask.

    Resolution order:
    1. If the rendered string is ChatML (contains ``<|im_start|>assistant\\n``)
       and the tokenizer supports ``return_offsets_mapping=True``, compute
       character-exact spans (correctly masking out ``<|im_start|>assistant\\n``
       and any empty ``<think>\\n\\n</think>\\n\\n`` boilerplate).
    2. Otherwise try ``apply_chat_template(..., return_assistant_tokens_mask=True, return_dict=True)``
       and accept it only when non-empty and non-zero.
    3. Otherwise fall back to the fixed message-boundary prefix diff.
    """
    resolved = profile_from_config(profile) if not isinstance(profile, ModelProfile) else profile.validate()
    prepared = normalize_messages_for_template(messages, arguments_as="dict")

    rendered: str | None = None
    try:
        rendered = render_chat(
            tokenizer, prepared, tools=tools, profile=resolved, add_generation_prompt=False
        )
    except Exception:
        rendered = None

    input_ids: list[int] | None = None
    mask: list[int] | None = None
    mask_source = ""

    # 1. Exact ChatML offset-mapping path (works reliably for Qwen3.5/3.8 fast tokenizers).
    if isinstance(rendered, str) and "<|im_start|>assistant\n" in rendered:
        spans = extract_chatml_assistant_spans(
            rendered, ignore_empty_think=resolved.ignore_empty_think
        )
        if spans and callable(tokenizer):
            try:
                encoded = tokenizer(
                    rendered, add_special_tokens=False, return_offsets_mapping=True
                )
                offsets = encoded.get("offset_mapping")
                ids = encoded.get("input_ids")
                if ids is not None and offsets is not None and len(ids) == len(offsets):
                    candidate_mask = _mask_from_offsets(
                        [(int(a), int(b)) for a, b in offsets], spans
                    )
                    if sum(candidate_mask) > 0:
                        input_ids = [int(x) for x in ids]
                        mask = candidate_mask
                        mask_source = "chatml_offset_mapping"
            except TypeError:
                pass

    # 2. Native HF return_assistant_tokens_mask path (only when non-zero).
    if input_ids is None:
        try:
            encoded = _call_apply_chat_template(
                tokenizer,
                prepared,
                tools=tools,
                profile=resolved,
                extra_kwargs={
                    "tokenize": True,
                    "add_generation_prompt": False,
                    "return_dict": True,
                    "return_assistant_tokens_mask": True,
                },
            )
            if isinstance(encoded, dict):
                cand_ids = encoded.get("input_ids")
                cand_mask = encoded.get("assistant_masks")
                if (
                    cand_ids is not None
                    and cand_mask is not None
                    and len(cand_ids) == len(cand_mask)
                    and sum(int(x) for x in cand_mask) > 0
                ):
                    input_ids = [int(x) for x in cand_ids]
                    mask = [1 if int(x) else 0 for x in cand_mask]
                    mask_source = "hf_assistant_tokens_mask"
        except (TypeError, ValueError, KeyError):
            pass

    # 3. Fixed prefix-diff fallback for non-ChatML / slow / fake tokenizers.
    if input_ids is None or mask is None:
        input_ids, mask = _prefix_diff_mask(
            tokenizer, prepared, tools=tools, profile=resolved
        )
        mask_source = "prefix_diff"

    supervised = sum(int(x) for x in mask)
    dropped_too_long = seq_len is not None and len(input_ids) > int(seq_len)
    labels = [
        tok if idx < len(mask) and int(mask[idx]) else -100
        for idx, tok in enumerate(input_ids)
    ]
    return {
        "input_ids": input_ids,
        "assistant_masks": mask,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "mask_source": mask_source,
        "rendered": rendered,
        "token_count": len(input_ids),
        "supervised_tokens": supervised,
        "dropped_too_long": dropped_too_long,
    }


def decode_generated_tokens(
    tokenizer: Any, token_ids: Any, *, profile: ModelProfile | None = None
) -> str:
    """Decode model generation without stripping ``<tool_call>`` tags.

    Uses ``skip_special_tokens=False`` and trims only chat stop delimiters so
    special/added tool tags can never be silently swallowed.
    """
    del profile
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    for token in _STOP_DELIMITERS:
        if token in text:
            text = text.replace(token, "")
    return text.strip()


def _contiguous_masked_segments(input_ids: list[int], mask: list[int]) -> list[list[int]]:
    segments: list[list[int]] = []
    current: list[int] = []
    for tok, flag in zip(input_ids, mask):
        if int(flag):
            current.append(int(tok))
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


def protocol_replay_check(
    tokenizer: Any,
    row: dict,
    *,
    profile: ModelProfile | dict | str | None = None,
) -> dict[str, Any]:
    """Verify end-to-end training-to-inference protocol consistency for one SFT row.

    Checks:
    - template rendering succeeds with ``tools`` and explicit profile kwargs;
    - assistant mask is non-zero and every system/user/tool segment is unmasked;
    - each supervised assistant segment decodes and parses back to the exact
      same tool call(s) or final answer as the SFT row.
    """
    messages = row.get("messages") or []
    tools = row.get("tools") or None
    errors: list[str] = []
    result = tokenize_with_assistant_mask(
        tokenizer, messages, tools=tools, profile=profile
    )
    if result["supervised_tokens"] <= 0:
        return {"ok": False, "errors": ["assistant mask is all zero"], "mask_source": result["mask_source"]}

    segments = _contiguous_masked_segments(result["input_ids"], result["assistant_masks"])
    expected_assistant = [m for m in messages if m.get("role") == "assistant"]
    if len(segments) != len(expected_assistant):
        errors.append(
            f"supervised assistant segment count ({len(segments)}) != "
            f"assistant message count ({len(expected_assistant)})"
        )
    else:
        for idx, (seg_ids, msg) in enumerate(zip(segments, expected_assistant)):
            decoded = decode_generated_tokens(tokenizer, seg_ids)
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                expected_fn = tool_calls[0].get("function") or {}
                expected_name = expected_fn.get("name")
                raw_args = expected_fn.get("arguments")
                expected_args = (
                    json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                )
                parsed = parse_tool_call(decoded)
                if parsed is None:
                    errors.append(f"assistant[{idx}] tool_call failed to parse from decoded tokens: {decoded!r}")
                elif parsed["name"] != expected_name or parsed["arguments"] != expected_args:
                    errors.append(
                        f"assistant[{idx}] parsed {parsed!r} != expected "
                        f"{{'name': {expected_name!r}, 'arguments': {expected_args!r}}}"
                    )
            else:
                if parse_tool_call(decoded) is not None:
                    errors.append(f"assistant[{idx}] final answer unexpectedly parsed as tool_call")
                expected_text = strip_thinking(str(msg.get("content") or ""))
                actual_text = strip_thinking(decoded)
                if expected_text and actual_text != expected_text:
                    errors.append(
                        f"assistant[{idx}] decoded final answer {actual_text!r} != expected {expected_text!r}"
                    )

    # Verify non-assistant turns contain zero masked tokens when ChatML rendered.
    rendered = result.get("rendered") or ""
    if "<|im_start|>" in rendered and result["mask_source"] == "chatml_offset_mapping":
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        for match in _CHATML_TURN_RE.finditer(rendered):
            role = match.group(1)
            if role == "assistant":
                continue
            turn_start, turn_end = match.start(), match.end()
            leaked = [
                i
                for i, (a, b) in enumerate(offsets)
                if b > a and a >= turn_start and b <= turn_end and result["assistant_masks"][i] == 1
            ]
            if leaked:
                errors.append(f"non-assistant role={role!r} has {len(leaked)} masked token(s)")

    return {
        "ok": not errors,
        "errors": errors,
        "mask_source": result["mask_source"],
        "token_count": result["token_count"],
        "supervised_tokens": result["supervised_tokens"],
    }
