"""Audit LoRA target-module coverage for Qwen3.5/3.8 hybrid multimodal models.

Why this exists
---------------
Qwen3.5/3.8 mixes full-attention layers with Gated DeltaNet (GDN) layers and
includes a native Vision Encoder.  A LoRA config that only lists
``q_proj/k_proj/v_proj/o_proj`` silently misses the GDN projections
(``in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj``), while naked suffix
matching (``out_proj``) risks attaching LoRA to the vision tower.

This script checks **every language layer**, verifies strict vision isolation,
and optionally applies LoRA + runs a multi-token per-family gradient check.

Local dry-run (no torch/model):
    python scripts/audit_lora_modules.py --dry-run --out module_audit.json

Real audit (cloud GPU):
    python scripts/audit_lora_modules.py --config configs/sft_9b_qlora.yaml \
        --apply-lora --grad-check --out module_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.chat_protocol import profile_from_config  # noqa: E402
from ailab.model_loader import (  # noqa: E402
    ATTENTION_TARGETS,
    FULL_TARGETS,
    GDN_TARGETS,
    MLP_TARGETS,
    build_language_target_regex,
    build_lora_config,
    count_trainable_vision_params,
    freeze_vision_modules,
    is_vision_module_name,
    load_model,
    load_tokenizer,
)

LAYER_RE = re.compile(r"(?:layers|h)\.(\d+)\.")
GRAD_CHECK_PROMPT = (
    "Inspect batch B-5001 status and summarize whether reinspection or hold is required."
)


def parse_targets(value: str) -> list[str]:
    if value == "all-linear":
        return list(FULL_TARGETS)
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or list(FULL_TARGETS)


def classify_module(name: str) -> tuple[str, int | None]:
    """Return (family, layer_index) for a module path."""
    if is_vision_module_name(name):
        return "vision", None
    lower = name.lower()
    match = LAYER_RE.search(name)
    layer = int(match.group(1)) if match else None
    if ".linear_attn." in lower or ".linear_attention." in lower or ".gated_deltanet." in lower:
        return "gdn", layer
    if ".self_attn." in lower or ".attention." in lower:
        return "attention", layer
    if ".mlp." in lower:
        return "mlp", layer
    return "other", layer


def _suffix(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def audit_module_names(
    names: list[str],
    targets: list[str],
    *,
    target_regex: str | None = None,
) -> dict:
    """Audit per-layer GDN/attention/MLP coverage and vision isolation.

    When ``target_regex`` is omitted (naked suffix matching), any vision module
    sharing a target suffix is recorded in ``vision_hits`` and fails the audit.
    When ``target_regex`` is supplied, only modules matching ``target_regex``
    are considered matched; excluded vision modules are logged under
    ``vision_excluded`` and any vision module still matched fails ``vision_hits``.
    """
    targets = list(dict.fromkeys(targets))
    compiled = re.compile(target_regex) if target_regex else None
    matched: Counter[str] = Counter()
    vision_hits: list[str] = []
    vision_excluded: list[str] = []
    layers: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    layer_families: dict[int, set[str]] = defaultdict(set)

    for name in names:
        family, layer = classify_module(name)
        suffix = _suffix(name)
        if compiled is not None:
            hit = bool(compiled.search(name))
            if family == "vision":
                if hit:
                    vision_hits.append(name)
                elif suffix in targets:
                    vision_excluded.append(name)
                continue
            if not hit:
                continue
        else:
            if suffix not in targets:
                continue
            if family == "vision":
                vision_hits.append(name)
                continue

        if layer is None:
            continue
        matched[suffix] += 1
        layers[layer][family].add(suffix)
        layer_families[layer].add(family)

    missing_targets = [target for target in targets if matched[target] == 0]
    missing_layers: dict[str, list[str]] = {}
    for layer in sorted(layers):
        families = layer_families[layer]
        problems: list[str] = []
        if "gdn" in families:
            problems.extend(
                f"gdn:{item}" for item in GDN_TARGETS if item not in layers[layer]["gdn"]
            )
        if "attention" in families:
            problems.extend(
                f"attention:{item}"
                for item in ATTENTION_TARGETS
                if item not in layers[layer]["attention"]
            )
        if "mlp" in families:
            problems.extend(
                f"mlp:{item}" for item in MLP_TARGETS if item not in layers[layer]["mlp"]
            )
        if problems:
            missing_layers[str(layer)] = problems

    return {
        "targets": targets,
        "target_regex": target_regex,
        "n_modules": len(names),
        "matched": dict(sorted(matched.items())),
        "missing_targets": missing_targets,
        "missing_layers": missing_layers,
        "vision_hits": vision_hits,
        "vision_excluded": sorted(set(vision_excluded)),
        "ok": not missing_targets and not missing_layers and not vision_hits,
    }


def mock_names(*, omit: str = "", vision_decoy: bool = False) -> list[str]:
    """Build a small Qwen3.5-like tree: 3 GDN layers + 1 attention layer."""
    names: list[str] = []
    for layer in range(4):
        prefix = f"model.language_model.layers.{layer}"
        names.extend(f"{prefix}.mlp.{item}" for item in MLP_TARGETS)
        if layer == 3:
            names.extend(f"{prefix}.self_attn.{item}" for item in ATTENTION_TARGETS)
        else:
            names.extend(f"{prefix}.linear_attn.{item}" for item in GDN_TARGETS)
        if omit:
            names = [name for name in names if not name.endswith(omit)]
    if vision_decoy:
        names.append("model.visual.blocks.0.attn.out_proj")
    return names


def apply_lora_and_check(
    model,
    tokenizer_id: str,
    targets: list[str],
    *,
    lora_cfg: dict | None = None,
    revision: str | None = None,
    freeze_vision: bool = True,
    grad_check: bool = False,
) -> dict:
    """Apply vision-isolated PEFT LoRA, verify matched modules and gradients."""
    from peft import get_peft_model

    if freeze_vision:
        freeze_vision_modules(model)

    cfg_dict = dict(lora_cfg or {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": targets})
    peft_cfg = build_lora_config(cfg_dict, freeze_vision=freeze_vision)
    model = get_peft_model(model, peft_cfg)
    if freeze_vision:
        freeze_vision_modules(model)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vision_trainable = count_trainable_vision_params(model)
    matched: Counter[str] = Counter()
    vision_lora: list[str] = []
    for name, _ in model.named_modules():
        if "lora_A" in name or "lora_B" in name:
            base = name.split(".lora_", 1)[0]
            if is_vision_module_name(base):
                vision_lora.append(base)
            matched[_suffix(base)] += 1

    missing_lora = [item for item in targets if matched[item] == 0]
    result: dict = {
        "trainable_params": int(trainable),
        "vision_trainable_params": int(vision_trainable),
        "lora_modules": dict(sorted(matched.items())),
        "missing_lora_targets": missing_lora,
        "vision_lora_hits": sorted(set(vision_lora)),
        "ok": (not vision_lora) and (vision_trainable == 0) and (not missing_lora),
    }

    if grad_check:
        import torch

        tokenizer = load_tokenizer(tokenizer_id, revision=revision)
        batch = tokenizer(GRAD_CHECK_PROMPT, return_tensors="pt")
        if batch["input_ids"].shape[-1] < 4:
            raise ValueError("grad_check input must tokenize to at least 4 tokens")
        batch = {key: value.to(model.device) for key, value in batch.items()}
        model.train()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        output = model(**batch, labels=batch["input_ids"])
        loss_val = float(output.loss.detach().float().item())
        loss_finite = bool(torch.isfinite(output.loss).item())
        result["grad_loss"] = loss_val
        result["grad_loss_finite"] = loss_finite
        if not loss_finite:
            result["ok"] = False
            return result

        output.loss.backward()
        family_nonzero: Counter[str] = Counter()
        family_nan: Counter[str] = Counter()
        vision_grad_hits: list[str] = []
        grad_sum = 0.0
        for name, param in model.named_parameters():
            if is_vision_module_name(name) and (param.requires_grad or param.grad is not None):
                vision_grad_hits.append(name)
            if param.requires_grad and param.grad is not None:
                grad_t = param.grad.detach().float()
                family, _ = classify_module(name)
                if not bool(torch.isfinite(grad_t).all().item()):
                    family_nan[family] += 1
                    continue
                norm = float(grad_t.norm().item())
                grad_sum += norm
                if norm > 0:
                    family_nonzero[family] += 1

        result["grad_norm_sum"] = float(grad_sum)
        result["grad_nonzero"] = int(sum(family_nonzero.values()))
        result["grad_nonzero_by_family"] = dict(sorted(family_nonzero.items()))
        result["grad_nan_by_family"] = dict(sorted(family_nan.items()))
        result["vision_grad_hits"] = vision_grad_hits

        missing_grad_families = [
            fam for fam in ("gdn", "attention", "mlp") if family_nonzero[fam] == 0
        ]
        result["missing_grad_families"] = missing_grad_families
        if missing_grad_families or family_nan or vision_grad_hits:
            result["ok"] = False
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--model-class", choices=["image-text", "auto-causal", ""], default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--omit", default="", help="dry-run: omit a target suffix to test failure")
    parser.add_argument("--vision-decoy", action="store_true", help="dry-run: add a vision out_proj decoy")
    parser.add_argument(
        "--naked-suffix",
        action="store_true",
        help="audit using naked suffix matching (no regex isolation; useful for negative tests)",
    )
    parser.add_argument("--target-modules", default="all-linear")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--apply-lora", action="store_true")
    parser.add_argument("--grad-check", action="store_true")
    parser.add_argument("--out", default="module_audit.json")
    args = parser.parse_args(argv)

    cfg: dict = {}
    if args.config:
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not args.model:
            args.model = str(cfg.get("model") or "")
        if not args.revision and cfg.get("revision"):
            args.revision = str(cfg["revision"])
        configured_targets = (cfg.get("lora") or {}).get("target_modules")
        if configured_targets and args.target_modules == "all-linear":
            args.target_modules = ",".join(str(item) for item in configured_targets)
        if cfg.get("quant") in {"4bit_nf4_double", "4bit"}:
            args.load_in_4bit = True

    targets = parse_targets(args.target_modules)
    lora_cfg = dict(cfg.get("lora") or {})
    if "target_modules" not in lora_cfg:
        lora_cfg["target_modules"] = targets
    profile = profile_from_config(cfg if cfg else (args.model or "Qwen/Qwen3.5-9B"))
    target_regex = (
        None
        if args.naked_suffix
        else (lora_cfg.get("target_regex") or build_language_target_regex(targets))
    )

    if args.dry_run:
        names = mock_names(omit=args.omit, vision_decoy=args.vision_decoy)
        report = audit_module_names(names, targets, target_regex=target_regex)
        report["mode"] = "dry-run"
        report["model"] = args.model or "mock-qwen3.5-hybrid"
        report["revision"] = args.revision or None
    else:
        if not args.model:
            parser.error("--model is required unless --dry-run")
        model, meta = load_model(
            args.model,
            profile=profile,
            model_class=args.model_class or None,
            revision=args.revision or None,
            quant="4bit_nf4_double" if args.load_in_4bit else "none",
            compute_dtype=str(cfg.get("compute_dtype") or "bfloat16"),
            load_dtype=cfg.get("load_dtype"),
        )
        names = [name for name, _ in model.named_modules()]
        report = audit_module_names(names, targets, target_regex=target_regex)
        report["mode"] = "real"
        report["model"] = args.model
        report["revision"] = args.revision or None
        report["load_meta"] = meta
        if args.apply_lora:
            report["lora"] = apply_lora_and_check(
                model,
                args.model,
                targets,
                lora_cfg=lora_cfg,
                revision=args.revision or None,
                freeze_vision=profile.freeze_vision,
                grad_check=args.grad_check,
            )
            if not report["lora"].get("ok"):
                report["ok"] = False

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"ok={report['ok']} matched={sum(report['matched'].values())} "
        f"missing_targets={report['missing_targets']} "
        f"missing_layers={len(report['missing_layers'])} "
        f"vision_hits={len(report['vision_hits'])} "
        f"vision_excluded={len(report['vision_excluded'])}"
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
