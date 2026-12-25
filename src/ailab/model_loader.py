"""Unified multimodal/causal model loader and vision-isolated LoRA helpers.

Standard library at import time: ``torch``, ``transformers``, and ``peft`` are
imported lazily inside functions so CPU-only tests remain fast and clean.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

from .chat_protocol import ModelProfile, profile_from_config

VISION_TOKENS = (
    "visual",
    "vision",
    "image_encoder",
    "patch_embed",
    "vision_tower",
    "mm_projector",
)

GDN_TARGETS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
FULL_TARGETS = ATTENTION_TARGETS + MLP_TARGETS + GDN_TARGETS

DEFAULT_LANGUAGE_TARGET_REGEX = (
    r"^(?!mtp\.)"
    r"(?!.*(?:visual|vision|image_encoder|patch_embed|vision_tower|mm_projector))"
    r".*(?:layers|h)\.\d+\.("
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj)"
    r")$"
)


def is_vision_module_name(name: str) -> bool:
    lower = str(name or "").lower()
    return any(token in lower for token in VISION_TOKENS)


def build_language_target_regex(targets: list[str] | tuple[str, ...] | None = None) -> str:
    """Build a PEFT target_modules regex restricted strictly to language layers."""
    if not targets or set(targets) == set(FULL_TARGETS):
        return DEFAULT_LANGUAGE_TARGET_REGEX
    chosen = set(targets)
    clauses: list[str] = []
    attn = [m for m in ATTENTION_TARGETS if m in chosen]
    gdn = [m for m in GDN_TARGETS if m in chosen]
    mlp = [m for m in MLP_TARGETS if m in chosen]
    other = [m for m in targets if m not in set(FULL_TARGETS)]
    if attn:
        clauses.append(r"self_attn\.(?:" + "|".join(re.escape(x) for x in attn) + r")")
    if gdn:
        clauses.append(r"linear_attn\.(?:" + "|".join(re.escape(x) for x in gdn) + r")")
    if mlp:
        clauses.append(r"mlp\.(?:" + "|".join(re.escape(x) for x in mlp) + r")")
    if other:
        clauses.append(r"[^.]+\.(?:" + "|".join(re.escape(x) for x in other) + r")")
    body = "|".join(clauses)
    return (
        r"^(?!mtp\.)"
        r"(?!.*(?:visual|vision|image_encoder|patch_embed|vision_tower|mm_projector))"
        rf".*(?:layers|h)\.\d+\.(?:{body})$"
    )


def freeze_vision_modules(model: Any) -> dict[str, int]:
    """Explicitly freeze every parameter belonging to vision/multimodal encoders."""
    frozen_params = 0
    frozen_tensors = 0
    for name, param in model.named_parameters():
        if is_vision_module_name(name):
            param.requires_grad = False
            frozen_params += int(param.numel())
            frozen_tensors += 1
    return {"frozen_params": frozen_params, "frozen_tensors": frozen_tensors}


def count_trainable_vision_params(model: Any) -> int:
    return sum(
        int(param.numel())
        for name, param in model.named_parameters()
        if param.requires_grad and is_vision_module_name(name)
    )


def build_lora_config(lora_cfg: dict, *, freeze_vision: bool = True):
    """Build a ``peft.LoraConfig`` that strictly isolates the vision tower."""
    from peft import LoraConfig

    target_regex = lora_cfg.get("target_regex")
    raw_targets = lora_cfg.get("target_modules")
    if target_regex:
        target_modules: str | list[str] = str(target_regex)
    elif freeze_vision and isinstance(raw_targets, (list, tuple)):
        target_modules = build_language_target_regex(list(raw_targets))
    elif isinstance(raw_targets, (list, tuple)):
        target_modules = list(raw_targets)
    else:
        target_modules = DEFAULT_LANGUAGE_TARGET_REGEX if freeze_vision else list(FULL_TARGETS)

    kwargs: dict[str, Any] = {
        "r": int(lora_cfg.get("r", 8)),
        "lora_alpha": int(lora_cfg.get("alpha", 16)),
        "lora_dropout": float(lora_cfg.get("dropout", 0.05)),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": target_modules,
    }
    if freeze_vision:
        excludes = list(lora_cfg.get("exclude_modules") or ["visual"])
        sig = inspect.signature(LoraConfig.__init__)
        if "exclude_modules" in sig.parameters:
            kwargs["exclude_modules"] = excludes
    return LoraConfig(**kwargs)


def load_tokenizer(
    model_id: str, *, revision: str | None = None, trust_remote_code: bool = True
):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision or None, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _resolve_torch_dtype(name: str | None, torch_mod: Any):
    if not name or name == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"unsupported dtype {name!r}")
    return mapping[key]


def load_model(
    model_id: str,
    *,
    profile: ModelProfile | dict | str | None = None,
    model_class: str | None = None,
    revision: str | None = None,
    quant: str = "none",
    compute_dtype: str = "bfloat16",
    load_dtype: str | None = None,
    device_map: str = "auto",
    adapter_path: str | None = None,
    is_trainable: bool = False,
    trust_remote_code: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a Qwen3.5/3.8 multimodal or causal LM with unified quantization,
    vision-encoder freezing, and optional PEFT adapter loading."""
    import torch

    resolved = (
        profile
        if isinstance(profile, ModelProfile)
        else profile_from_config(profile if profile is not None else model_id)
    )
    chosen_class = model_class or resolved.model_class
    compute_dt = _resolve_torch_dtype(compute_dtype, torch)
    load_dt = _resolve_torch_dtype(load_dtype or compute_dtype, torch)

    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "device_map": device_map,
    }
    if revision:
        kwargs["revision"] = revision

    if quant in {"4bit_nf4_double", "4bit"}:
        from transformers import BitsAndBytesConfig

        bnb_compute = compute_dt if compute_dt != "auto" else torch.bfloat16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=bnb_compute,
        )
        if load_dt != "auto":
            kwargs["torch_dtype"] = load_dt
    else:
        kwargs["torch_dtype"] = load_dt

    if chosen_class == "image-text":
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        loaded_class = type(model).__name__
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        loaded_class = type(model).__name__

    vision_stats = {"frozen_params": 0, "frozen_tensors": 0}
    if resolved.freeze_vision:
        vision_stats = freeze_vision_modules(model)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=is_trainable
        )

    meta = {
        "model": model_id,
        "revision": revision,
        "requested_model_class": chosen_class,
        "loaded_model_class": loaded_class,
        "quant": quant,
        "compute_dtype": compute_dtype,
        "load_dtype": load_dtype or compute_dtype,
        "freeze_vision": resolved.freeze_vision,
        "vision_frozen_params": vision_stats["frozen_params"],
        "vision_frozen_tensors": vision_stats["frozen_tensors"],
        "adapter_path": str(adapter_path) if adapter_path else None,
        "profile": resolved.to_dict(),
    }
    return model, meta
