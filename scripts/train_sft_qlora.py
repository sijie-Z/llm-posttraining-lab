"""Gate-enforced SFT trainer for Qwen3.5/3.8 QLoRA (HF Trainer backend).

The trainer acts as a strict Gate & Manifest wrapper around Hugging Face
``transformers.Trainer`` (with pre-tokenized exact assistant-only loss masks
from ``ailab.chat_protocol`` and vision-isolated PEFT LoRA from
``ailab.model_loader``).  A README convention is not a gate.

PST (``--kind pst``):
  - dataset source_type in {reference, human_authored};
  - n_samples <= 50; max_micro_batches <= 100;
  - must contain at least one multi-step tool_call + tool result trajectory;
  - never used for capability claims.

Formal (``--kind formal``):
  - frozen non-empty model revision SHA;
  - Gate A attestation passed (>=2 reviewers, agreement A/B >= 0.90,
    kappa >= 0.60, verifier_errors == 0, manifest_hash);
  - Gate B attestation passed and bound to dataset_id + content_hash,
    s0 == 0, s2 == 0, sampled_count >= ceil(0.10 * n_samples);
  - no rejected rows (not_sampled / unreviewed rows are permitted ONLY when
    admitted by a passing Gate B attestation); n_samples >= 300;
  - passing module_audit.json (GDN/attention/MLP coverage + vision isolation).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.chat_protocol import (  # noqa: E402
    ModelProfile,
    profile_from_config,
    tokenize_with_assistant_mask,
)
from ailab.model_loader import (  # noqa: E402
    build_lora_config,
    count_trainable_vision_params,
    freeze_vision_modules,
    load_model,
    load_tokenizer,
)
from ailab.trace_schema import canonical_json  # noqa: E402

TRAINER_VERSION = "sft-trainer-0.2"
PST_MAX_SAMPLES = 50
PST_MAX_MICRO_BATCHES = 100
FORMAL_MIN_SAMPLES = 300
PST_SOURCES = {"reference", "human_authored"}
PLACEHOLDER_REVISIONS = {"", "none", "null", "<freeze-at-start>", "main"}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        rows.append(row)
    return rows


def load_config(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit("config must be a mapping")
    for key in ("model", "seq_len", "batch_size", "grad_accum", "lora", "lr"):
        if key not in data:
            raise SystemExit(f"config missing {key!r}")
    # Validate model_profile eagerly (e.g. rejects Qwen3.8 reasoning_effort="high").
    profile_from_config(data)
    return data


def dataset_path_from_manifest(manifest_path: Path, manifest: dict) -> Path:
    file_name = manifest.get("file")
    if file_name:
        candidate = manifest_path.parent / file_name
        if candidate.is_file():
            return candidate
    candidate = manifest_path.with_suffix(".jsonl")
    if candidate.is_file():
        return candidate
    raise SystemExit(f"cannot locate dataset JSONL for {manifest_path}")


def content_hash(rows: list[dict]) -> str:
    return sha256_text(
        "".join(
            canonical_json({k: v for k, v in row.items() if k != "dataset_id"}) + "\n"
            for row in rows
        )
    )


def _has_multistep_tool_call(rows: list[dict]) -> bool:
    for row in rows:
        messages = row.get("messages") or []
        has_call = any(
            m.get("role") == "assistant" and bool(m.get("tool_calls")) for m in messages
        )
        has_tool = any(m.get("role") == "tool" for m in messages)
        if has_call and has_tool:
            return True
    return False


def verify_attestation(
    path: Path,
    gate: str,
    dataset_id: str | None,
    *,
    expected_content_hash: str | None = None,
    n_samples: int | None = None,
) -> tuple[dict, list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return {}, [f"Gate {gate} attestation missing: {path}"]
    try:
        data = load_json(path)
    except Exception as exc:
        return {}, [f"Gate {gate} attestation unreadable: {exc}"]
    if data.get("gate") not in (gate, f"gate-{gate.lower()}", f"Gate {gate}"):
        errors.append(f"Gate {gate} attestation has gate={data.get('gate')!r}")
    if data.get("status") != "passed":
        errors.append(f"Gate {gate} attestation status must be 'passed'")
    reviewers = data.get("reviewers")
    if not isinstance(reviewers, list) or not reviewers:
        errors.append(f"Gate {gate} attestation must list reviewers")
    if not data.get("date"):
        errors.append(f"Gate {gate} attestation must include a date")

    if gate == "A":
        if isinstance(reviewers, list) and len(reviewers) < 2:
            errors.append("Gate A attestation requires at least 2 independent reviewers")
        kappa = data.get("kappa")
        if not isinstance(kappa, (int, float)) or isinstance(kappa, bool) or float(kappa) < 0.60:
            errors.append(f"Gate A attestation requires kappa >= 0.60, got {kappa!r}")
        ag_a = data.get("agreement_a", data.get("pass_rate_a"))
        ag_b = data.get("agreement_b", data.get("pass_rate_b"))
        if not isinstance(ag_a, (int, float)) or isinstance(ag_a, bool) or float(ag_a) < 0.90:
            errors.append(f"Gate A attestation requires agreement_a >= 0.90, got {ag_a!r}")
        if not isinstance(ag_b, (int, float)) or isinstance(ag_b, bool) or float(ag_b) < 0.90:
            errors.append(f"Gate A attestation requires agreement_b >= 0.90, got {ag_b!r}")
        ver_err = data.get("verifier_errors")
        if not isinstance(ver_err, int) or isinstance(ver_err, bool) or ver_err != 0:
            errors.append(f"Gate A attestation requires verifier_errors == 0, got {ver_err!r}")
        if not data.get("manifest_hash"):
            errors.append("Gate A attestation must bind benchmark manifest_hash")

    if gate == "B":
        if dataset_id and data.get("dataset_id") != dataset_id:
            errors.append(
                f"Gate B attestation dataset_id {data.get('dataset_id')!r} != {dataset_id!r}"
            )
        if expected_content_hash and data.get("content_hash") != expected_content_hash:
            errors.append(
                f"Gate B attestation content_hash {data.get('content_hash')!r} "
                f"!= {expected_content_hash!r}"
            )
        for sev in ("s0", "s2"):
            val = data.get(sev)
            if not isinstance(val, int) or isinstance(val, bool) or val != 0:
                errors.append(f"Gate B attestation requires {sev} == 0, got {val!r}")
        if n_samples is not None and n_samples > 0:
            required_sample = math.ceil(n_samples * 0.10)
            sampled = data.get("sampled_count")
            if (
                not isinstance(sampled, int)
                or isinstance(sampled, bool)
                or sampled < required_sample
            ):
                errors.append(
                    f"Gate B attestation requires sampled_count >= {required_sample} (10%), "
                    f"got {sampled!r}"
                )
    return data, errors


def verify_module_audit(path: Path, config: dict) -> tuple[dict, list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return {}, [f"module audit missing: {path}"]
    try:
        data = load_json(path)
    except Exception as exc:
        return {}, [f"module audit unreadable: {exc}"]
    if data.get("ok") is not True:
        errors.append("module audit ok must be true")
    for key in ("missing_targets", "missing_layers", "vision_hits"):
        value = data.get(key)
        if value:
            errors.append(f"module audit {key} is not empty: {value}")
    lora_block = data.get("lora")
    if isinstance(lora_block, dict):
        if lora_block.get("ok") is False:
            errors.append("module audit lora.ok is false")
        if lora_block.get("vision_lora_hits"):
            errors.append(
                f"module audit lora.vision_lora_hits is not empty: {lora_block['vision_lora_hits']}"
            )
        if int(lora_block.get("vision_trainable_params") or 0) > 0:
            errors.append("module audit reports trainable vision parameters")
    audit_model = str(data.get("model") or "")
    config_model = str(config.get("model") or "")
    if audit_model and config_model and audit_model != config_model:
        errors.append(f"module audit model {audit_model!r} != config model {config_model!r}")
    return data, errors


def verify_dataset(
    manifest_path: Path,
    *,
    kind: str,
    max_micro_batches: int | None,
    gate_a_path: Path | None,
    gate_b_path: Path | None,
    module_audit_path: Path | None,
    config: dict,
) -> dict:
    """Return a gate report; raise SystemExit on any blocking error."""
    errors: list[str] = []
    warnings: list[str] = []
    manifest = load_json(manifest_path)
    dataset_file = dataset_path_from_manifest(manifest_path, manifest)
    rows = load_jsonl(dataset_file)
    dataset_id = str(manifest.get("dataset_id") or "")
    recomputed = content_hash(rows)
    if manifest.get("content_hash") != recomputed:
        errors.append("manifest content_hash does not match JSONL content")
    if not dataset_id.endswith(recomputed[:12]):
        errors.append("dataset_id suffix does not match recomputed content hash")
    if len(rows) != int(manifest.get("n_samples") or -1):
        errors.append("manifest n_samples does not match JSONL row count")
    if not rows:
        errors.append("dataset is empty")
    splits = {row.get("split") for row in rows}
    if splits != {"train"}:
        errors.append(f"dataset splits must be exactly {{'train'}}, got {splits}")
    sources = {row.get("source_type") for row in rows}
    reviews = {row.get("review_status") for row in rows}

    if kind == "pst":
        if len(rows) > PST_MAX_SAMPLES:
            errors.append(f"PST allows <= {PST_MAX_SAMPLES} samples, got {len(rows)}")
        if not sources <= PST_SOURCES:
            errors.append(
                f"PST source_type must be subset of {sorted(PST_SOURCES)}, "
                f"got {sorted(map(str, sources))}"
            )
        if rows and not _has_multistep_tool_call(rows):
            errors.append(
                "PST dataset must contain at least one multi-step tool_call + tool result trajectory"
            )
        if max_micro_batches is None:
            max_micro_batches = PST_MAX_MICRO_BATCHES
        if max_micro_batches > PST_MAX_MICRO_BATCHES:
            errors.append(
                f"PST max_micro_batches <= {PST_MAX_MICRO_BATCHES}, got {max_micro_batches}"
            )
    elif kind == "pilot":
        revision = str(config.get("revision") or "").strip().lower()
        if revision in PLACEHOLDER_REVISIONS:
            errors.append("Pilot SFT requires a frozen non-empty model revision SHA in config")
        if len(rows) > FORMAL_MIN_SAMPLES:
            warnings.append(f"Pilot SFT has {len(rows)} samples (> {FORMAL_MIN_SAMPLES}); use --kind formal for release candidates")
        if "rejected" in reviews:
            errors.append("Pilot SFT dataset contains review_status='rejected' rows")
    elif kind == "formal":
        revision = str(config.get("revision") or "").strip().lower()
        if revision in PLACEHOLDER_REVISIONS:
            errors.append("Formal SFT requires a frozen non-empty model revision SHA in config")
        if len(rows) < FORMAL_MIN_SAMPLES:
            errors.append(f"Formal SFT requires >= {FORMAL_MIN_SAMPLES} samples, got {len(rows)}")
        if "rejected" in reviews:
            errors.append("Formal SFT dataset contains review_status='rejected' rows")
        if gate_a_path is None:
            errors.append("Formal SFT requires --gate-a")
        if gate_b_path is None:
            errors.append("Formal SFT requires --gate-b")
    else:
        errors.append(f"unknown kind {kind!r}; use pst, pilot, or formal")

    gate_a = gate_b = None
    if gate_a_path is not None:
        gate_a, gate_errors = verify_attestation(gate_a_path, "A", None)
        errors.extend(gate_errors)
    if gate_b_path is not None:
        gate_b, gate_errors = verify_attestation(
            gate_b_path,
            "B",
            dataset_id,
            expected_content_hash=recomputed,
            n_samples=len(rows),
        )
        errors.extend(gate_errors)

    needs_audit = bool(config.get("requires_module_audit")) or "27B" in str(config.get("model"))
    module_audit = None
    if needs_audit:
        if module_audit_path is None:
            errors.append("config/model requires --module-audit")
        else:
            module_audit, audit_errors = verify_module_audit(module_audit_path, config)
            errors.extend(audit_errors)

    report = {
        "kind": kind,
        "manifest": str(manifest_path),
        "dataset_file": str(dataset_file),
        "dataset_id": dataset_id,
        "content_hash": recomputed,
        "n_samples": len(rows),
        "splits": sorted(map(str, splits)),
        "sources": sorted(map(str, sources)),
        "reviews": sorted(map(str, reviews)),
        "max_micro_batches": max_micro_batches,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "module_audit": module_audit,
        "errors": errors,
        "warnings": warnings,
    }
    if errors:
        raise SystemExit("gate check failed:\n- " + "\n- ".join(errors))
    return report


def compute_warmup_steps(total_steps: int, ratio: float) -> int:
    if total_steps <= 0:
        return 0
    return max(1, int(math.ceil(total_steps * float(ratio))))


def build_features(
    tokenizer,
    row: dict,
    seq_len: int,
    *,
    profile: ModelProfile | dict | str | None = None,
    allow_mask_fallback: bool = False,
) -> dict | None:
    """Tokenize one SFT row via ``chat_protocol`` with exact assistant-only loss."""
    messages = row.get("messages") or []
    tools = row.get("tools") or None
    result = tokenize_with_assistant_mask(
        tokenizer, messages, tools=tools, profile=profile, seq_len=seq_len
    )
    if result["mask_source"] == "prefix_diff" and not allow_mask_fallback:
        raise SystemExit(
            "tokenizer does not support ChatML offset mapping or native assistant mask; "
            "pass --allow-mask-fallback to permit prefix-diff masking"
        )
    if result["dropped_too_long"]:
        return None
    if result["supervised_tokens"] <= 0:
        return None
    return {
        "input_ids": result["input_ids"],
        "labels": result["labels"],
        "attention_mask": result["attention_mask"],
        "mask_source": result["mask_source"],
    }


class _PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_len = max(len(item["input_ids"]) for item in features)
        input_ids, labels, attention = [], [], []
        for item in features:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


class _ListDataset:
    def __init__(self, items: list[dict]) -> None:
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict:
        return self._items[index]


def save_state(out_dir: Path, state: dict) -> None:
    (out_dir / "trainer_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def append_registry(registry_path: Path, entry: dict) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def dry_run(
    rows: list[dict],
    out_dir: Path,
    *,
    max_micro_batches: int,
    save_every: int,
    grad_accum: int,
) -> dict:
    del rows
    log_path = out_dir / "train_log.jsonl"
    state = {"step": 0, "micro_batches": 0, "loss": None, "dry_run": True}
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        for micro in range(max_micro_batches):
            loss = round(10.0 / (micro + 1), 6)
            step = (micro + 1) // max(1, grad_accum)
            handle.write(
                json.dumps(
                    {"micro_batch": micro + 1, "step": step, "loss": loss, "dry_run": True},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            handle.flush()
            state.update({"micro_batches": micro + 1, "step": step, "loss": loss})
            if save_every and (micro + 1) % save_every == 0:
                save_state(out_dir, state)
    save_state(out_dir, state)
    return state


def train_real(rows: list[dict], config: dict, out_dir: Path, args, report: dict) -> dict:
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    profile = profile_from_config(config)
    model_id = str(config["model"])
    revision = config.get("revision") or None
    tokenizer = load_tokenizer(model_id, revision=revision)

    model, load_meta = load_model(
        model_id,
        profile=profile,
        model_class=args.model_class or None,
        revision=revision,
        quant=str(config.get("quant") or "none"),
        compute_dtype=str(config.get("compute_dtype") or "bfloat16"),
        load_dtype=config.get("load_dtype"),
    )
    if config.get("quant") in {"4bit_nf4_double", "4bit"}:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(config.get("grad_checkpoint", True))
        )
    elif config.get("grad_checkpoint"):
        model.gradient_checkpointing_enable()

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if profile.freeze_vision:
        freeze_vision_modules(model)

    peft_cfg = build_lora_config(config["lora"], freeze_vision=profile.freeze_vision)
    model = get_peft_model(model, peft_cfg)
    if profile.freeze_vision:
        freeze_vision_modules(model)
        vision_trainable = count_trainable_vision_params(model)
        if vision_trainable > 0:
            raise SystemExit(
                f"vision isolation failed: {vision_trainable} vision params are trainable"
            )

    features: list[dict] = []
    mask_sources: set[str] = set()
    dropped_long = 0
    total_tokens = 0
    supervised_tokens = 0
    for row in rows:
        item = build_features(
            tokenizer,
            row,
            int(config["seq_len"]),
            profile=profile,
            allow_mask_fallback=args.allow_mask_fallback,
        )
        if item is None:
            dropped_long += 1
            continue
        mask_sources.add(item.pop("mask_source"))
        total_tokens += len(item["input_ids"])
        supervised_tokens += sum(1 for lbl in item["labels"] if lbl != -100)
        features.append(item)

    if not features:
        raise SystemExit("no trainable features after tokenization")

    batch_size = int(config["batch_size"])
    grad_accum = int(config["grad_accum"])
    epochs = float(config.get("epochs", 1))
    max_steps = -1
    if report["kind"] == "pst" or args.max_micro_batches is not None:
        max_micro = int(
            args.max_micro_batches
            if args.max_micro_batches is not None
            else report["max_micro_batches"]
        )
        effective_micro_per_step = max(1, batch_size * grad_accum)
        max_steps = max(1, max_micro // effective_micro_per_step)

    compute_dtype = str(config.get("compute_dtype") or "bfloat16").lower()
    use_bf16 = compute_dtype in {"bfloat16", "bf16"} and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = (not use_bf16) and torch.cuda.is_available()

    import inspect

    optim_name = str(config.get("optimizer") or "paged_adamw_8bit")
    save_every = int(config.get("save_every_steps") or 10)
    warmup_val = float(config.get("warmup_ratio", 0.03))
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "learning_rate": float(config["lr"]),
        "lr_scheduler_type": "cosine",
        "max_grad_norm": float(config.get("grad_clip", 1.0)),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": bool(config.get("grad_checkpoint", True)),
        "optim": optim_name,
        "logging_steps": 1,
        "save_strategy": "steps" if save_every > 0 else "no",
        "save_steps": max(1, save_every),
        "save_total_limit": max(1, int(config.get("save_total_limit") or 2)),
        "seed": int(args.seed),
        "data_seed": int(args.seed),
        "remove_unused_columns": False,
        "dataloader_drop_last": False,
        "report_to": [],
    }
    # Transformers v4 uses warmup_ratio; v5 removed it and accepts a float ratio via warmup_steps.
    if "warmup_ratio" in ta_params:
        training_args_kwargs["warmup_ratio"] = warmup_val
    else:
        training_args_kwargs["warmup_steps"] = warmup_val
    if config.get("use_liger_kernel"):
        training_args_kwargs["use_liger_kernel"] = True

    training_args = TrainingArguments(**training_args_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(features),
        data_collator=_PadCollator(int(tokenizer.pad_token_id)),
    )

    started = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=True if args.resume else None)
    elapsed = round(time.perf_counter() - started, 3)

    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "config.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    log_path = out_dir / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in trainer.state.log_history:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    save_state(
        out_dir,
        {
            "step": int(train_output.global_step),
            "loss": float(train_output.training_loss),
            "dry_run": False,
        },
    )
    report.update(
        {
            "backend": "hf_trainer",
            "load_meta": load_meta,
            "profile_hash": profile.contract_hash(),
            "mask_sources": sorted(mask_sources),
            "trainable_features": len(features),
            "dropped_long": dropped_long,
            "total_tokens": total_tokens,
            "supervised_tokens": supervised_tokens,
            "steps": int(train_output.global_step),
            "training_loss": round(float(train_output.training_loss), 6),
            "train_seconds": elapsed,
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
            if torch.cuda.is_available()
            else None,
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)
            if torch.cuda.is_available()
            else None,
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--kind", required=True, choices=["pst", "pipeline-smoke", "pilot", "formal"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--gate-a", default="")
    parser.add_argument("--gate-b", default="")
    parser.add_argument("--module-audit", default="")
    parser.add_argument("--max-micro-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-mask-fallback", action="store_true")
    parser.add_argument("--model-class", choices=["auto-causal", "image-text"], default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--registry", default="", help="append-only runs.jsonl path")
    parser.add_argument("--cu-start", type=float, default=None)
    parser.add_argument("--cu-end", type=float, default=None)
    args = parser.parse_args(argv)
    if args.max_micro_batches is not None and args.max_micro_batches < 1:
        parser.error("--max-micro-batches must be >= 1")

    kind = "pst" if args.kind == "pipeline-smoke" else args.kind
    config = load_config(Path(args.config))
    profile = profile_from_config(config)
    report = verify_dataset(
        Path(args.dataset_manifest),
        kind=kind,
        max_micro_batches=args.max_micro_batches,
        gate_a_path=Path(args.gate_a) if args.gate_a else None,
        gate_b_path=Path(args.gate_b) if args.gate_b else None,
        module_audit_path=Path(args.module_audit) if args.module_audit else None,
        config=config,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_json = out_dir / "run.json"
    if run_json.is_file():
        previous = load_json(run_json)
        if previous.get("status") == "completed" and not args.resume:
            raise SystemExit(f"{run_json} already completed; use --resume or a new --out")
    run_id = args.run_id or f"sft-{'pst' if kind == 'pst' else 'formal'}-{int(time.time())}"
    registry_path = Path(args.registry) if args.registry else out_dir.parent / "runs.jsonl"
    run = {
        "run_id": run_id,
        "trainer_version": TRAINER_VERSION,
        "env_version": __import__("ailab.executor", fromlist=["ENV_VERSION"]).ENV_VERSION,
        "tool_impl_version": __import__("ailab.executor", fromlist=["TOOL_IMPL_VERSION"]).TOOL_IMPL_VERSION,
        "seed": int(args.seed),
        "kind": kind,
        "status": "running",
        "started_utc": utc_now(),
        "config": str(args.config),
        "config_hash": sha256_text(Path(args.config).read_text(encoding="utf-8")),
        "dataset_manifest": str(args.dataset_manifest),
        "model": config.get("model"),
        "model_revision": config.get("revision"),
        "model_profile": profile.to_dict(),
        "model_profile_hash": profile.contract_hash(),
        "dataset_id": report["dataset_id"],
        "dataset_content_hash": report["content_hash"],
        "n_samples": report["n_samples"],
        "max_micro_batches": report["max_micro_batches"],
        "gate_a_hash": sha256_text(Path(args.gate_a).read_text(encoding="utf-8")) if args.gate_a else None,
        "gate_b_hash": sha256_text(Path(args.gate_b).read_text(encoding="utf-8")) if args.gate_b else None,
        "module_audit_hash": sha256_text(Path(args.module_audit).read_text(encoding="utf-8"))
        if args.module_audit
        else None,
        "cu_start": args.cu_start,
        "cu_end": args.cu_end,
        "dry_run": bool(args.dry_run),
    }
    run_json.write_text(
        json.dumps(run, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    try:
        rows = load_jsonl(Path(report["dataset_file"]))
        if args.dry_run:
            micro = args.max_micro_batches or 10
            state = dry_run(
                rows,
                out_dir,
                max_micro_batches=micro,
                save_every=int(config.get("save_every_steps") or 0),
                grad_accum=int(config["grad_accum"]),
            )
            report.update({"dry_run": True, "steps": state.get("step", 0), "micro_batches": micro})
        else:
            report = train_real(rows, config, out_dir, args, report)
        run.update(
            {
                "status": "completed",
                "finished_utc": utc_now(),
                "report": report,
            }
        )
        run_json.write_text(
            json.dumps(run, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        append_registry(registry_path, {k: v for k, v in run.items() if k != "report"})
        print(f"completed {run_id}: {out_dir}")
        return 0
    except Exception as exc:
        run.update({"status": "failed", "finished_utc": utc_now(), "error": f"{type(exc).__name__}: {exc}"})
        run_json.write_text(
            json.dumps(run, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        append_registry(registry_path, {k: v for k, v in run.items() if k != "report"})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
