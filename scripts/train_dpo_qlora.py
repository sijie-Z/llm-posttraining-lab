"""Exact single-GPU QLoRA DPO trainer for tool-calling agents (zero extra ref-model VRAM).

Design (matches v3.5-FINAL scientific discipline):
  1. Initializes from the trained SFT LoRA adapter (``--init-adapter``), NOT the base model.
  2. Precomputes exact scalar ``(ref_chosen_logp, ref_rejected_logp)`` ONCE in
     ``torch.inference_mode()`` using the exact initial SFT policy (pi_ref == pi_SFT),
     fitting comfortably on a single L4 24GB GPU without loading a second 9B model.
  3. Sums log-probabilities strictly over **assistant** tokens via
     ``ailab.chat_protocol.tokenize_with_assistant_mask`` so deterministic tool
     observation JSONs never contaminate preference rewards.
  4. Supports optional RPO/NLL anchor (``rpo_alpha``) to prevent likelihood
     displacement and preserve tool-call formatting.
  5. Writes ``adapter/``, ``tokenizer/``, ``config.yaml``, ``train_log.jsonl``,
     and ``run.json`` in the same layout expected by ``validate_adapter.py``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.chat_protocol import profile_from_config, tokenize_with_assistant_mask  # noqa: E402
from ailab.executor import ENV_VERSION, TOOL_IMPL_VERSION  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.model_loader import (  # noqa: E402
    count_trainable_vision_params,
    freeze_vision_modules,
    load_model,
    load_tokenizer,
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {}),
            },
        }
        for name, schema in TOOL_SCHEMAS.items()
    ]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def sequence_logp(logits, labels, *, average: bool = False):
    """Compute shifted per-sequence log-probability strictly over ``labels != -100``."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_logp = token_logp * mask.to(token_logp.dtype)
    summed = masked_logp.sum(dim=-1)
    if average:
        denom = mask.sum(dim=-1).clamp(min=1).to(summed.dtype)
        return summed / denom
    return summed


def dpo_loss_terms(
    pi_chosen_logp,
    pi_rejected_logp,
    ref_chosen_logp,
    ref_rejected_logp,
    *,
    beta: float = 0.1,
    rpo_alpha: float = 0.0,
    chosen_nll=None,
):
    """Exact DPO loss + reward diagnostics (optionally plus RPO/NLL anchor)."""
    import torch.nn.functional as F

    chosen_delta = pi_chosen_logp - ref_chosen_logp
    rejected_delta = pi_rejected_logp - ref_rejected_logp
    margin = beta * (chosen_delta - rejected_delta)
    dpo_loss = -F.logsigmoid(margin).mean()
    total_loss = dpo_loss
    if rpo_alpha > 0.0 and chosen_nll is not None:
        total_loss = total_loss + float(rpo_alpha) * chosen_nll.mean()
    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss.detach(),
        "margin": margin.detach().mean(),
        "chosen_delta": chosen_delta.detach().mean(),
        "rejected_delta": rejected_delta.detach().mean(),
        "reward_acc": (margin.detach() > 0).float().mean(),
    }


def _tokenize_pair(tokenizer, pair: dict[str, Any], *, profile, seq_len: int, tools: list[dict]) -> dict[str, Any] | None:
    prompt = list(pair.get("prompt") or [])
    chosen = list(pair.get("chosen") or [])
    rejected = list(pair.get("rejected") or [])
    if not prompt or not chosen or not rejected:
        return None
    tok_c = tokenize_with_assistant_mask(
        tokenizer, prompt + chosen, tools=tools, profile=profile, seq_len=seq_len
    )
    tok_r = tokenize_with_assistant_mask(
        tokenizer, prompt + rejected, tools=tools, profile=profile, seq_len=seq_len
    )
    if tok_c["dropped_too_long"] or tok_r["dropped_too_long"]:
        return None
    if tok_c["supervised_tokens"] <= 0 or tok_r["supervised_tokens"] <= 0:
        return None
    return {
        "pair_id": pair.get("pair_id"),
        "task_id": pair.get("task_id"),
        "defect_type": pair.get("defect_type"),
        "chosen_ids": tok_c["input_ids"],
        "chosen_labels": tok_c["labels"],
        "chosen_sup": tok_c["supervised_tokens"],
        "rejected_ids": tok_r["input_ids"],
        "rejected_labels": tok_r["labels"],
        "rejected_sup": tok_r["supervised_tokens"],
        "mask_sources": (tok_c["mask_source"], tok_r["mask_source"]),
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pairs", required=True, help="dpo_pairs.jsonl path")
    parser.add_argument("--init-adapter", required=True, help="SFT LoRA adapter directory (also used as exact pi_ref)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import torch
    import yaml

    cfg_path = Path(args.config)
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    pairs_path = Path(args.pairs)
    raw_pairs = _load_jsonl(pairs_path)
    if not raw_pairs:
        raise SystemExit(f"no preference pairs in {pairs_path}")

    # Strict sealing guard: never allow non-train splits into DPO!
    non_train = [p.get("split") for p in raw_pairs if p.get("split") != "train"]
    if non_train:
        raise SystemExit(f"refusing non-train pairs in DPO: {sorted(set(str(x) for x in non_train))}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    profile = profile_from_config(config)
    model_id = str(config["model"])
    revision = config.get("revision") or None
    seq_len = int(config.get("seq_len", 2048))
    beta = float(config.get("beta", 0.1))
    rpo_alpha = float(config.get("rpo_alpha", 0.1))
    average_logp = bool(config.get("average_logp", False))
    epochs = int(config.get("epochs", 1))
    grad_accum = max(1, int(config.get("grad_accum", 4)))
    base_lr = float(config.get("lr", 5.0e-6))
    warmup_ratio = float(config.get("warmup_ratio", 0.10))
    grad_clip = float(config.get("grad_clip", 1.0))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started_utc = utc_now()
    t0 = time.perf_counter()

    tokenizer = load_tokenizer(model_id, revision=revision)
    tools = _tool_specs()
    items: list[dict[str, Any]] = []
    dropped_long = 0
    mask_sources: set[str] = set()
    for pair in raw_pairs:
        item = _tokenize_pair(tokenizer, pair, profile=profile, seq_len=seq_len, tools=tools)
        if item is None:
            dropped_long += 1
            continue
        mask_sources.update(item.pop("mask_sources"))
        items.append(item)
    if not items:
        raise SystemExit("no usable DPO pairs after tokenization")
    print(f"tokenized {len(items)}/{len(raw_pairs)} DPO pairs (dropped={dropped_long}, masks={sorted(mask_sources)})", flush=True)

    model, load_meta = load_model(
        model_id,
        profile=profile,
        revision=revision,
        quant=str(config.get("quant") or "4bit_nf4_double"),
        compute_dtype=str(config.get("compute_dtype") or "bfloat16"),
        load_dtype=config.get("load_dtype"),
        adapter_path=str(args.init_adapter),
        is_trainable=True,
    )
    if bool(config.get("grad_checkpoint", True)) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if profile.freeze_vision:
        freeze_vision_modules(model)
        v_train = count_trainable_vision_params(model)
        if v_train > 0:
            raise SystemExit(f"vision isolation failed: {v_train} vision params trainable")

    # Pass 1: exact pi_ref logps from initial SFT adapter (zero extra VRAM!).
    model.eval()
    device = next(model.parameters()).device
    print("pass 1/2: precomputing exact reference log-probs from init SFT adapter...", flush=True)
    with torch.inference_mode():
        for idx, item in enumerate(items, start=1):
            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            c_lbl = torch.tensor([item["chosen_labels"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            r_lbl = torch.tensor([item["rejected_labels"]], dtype=torch.long, device=device)
            ref_c = sequence_logp(model(input_ids=c_ids).logits, c_lbl, average=average_logp)
            ref_r = sequence_logp(model(input_ids=r_ids).logits, r_lbl, average=average_logp)
            item["ref_c"] = float(ref_c.item())
            item["ref_r"] = float(ref_r.item())
            if idx % 20 == 0 or idx == len(items):
                print(f"  ref logps {idx}/{len(items)}", flush=True)

    # Pass 2: DPO training loop.
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim_name = str(config.get("optimizer") or "paged_adamw_8bit")
    if optim_name == "paged_adamw_8bit":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=base_lr, betas=(0.9, 0.999), weight_decay=0.0)
        except Exception:
            optimizer = torch.optim.AdamW(trainable, lr=base_lr)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=base_lr)

    schedule_pairs: list[dict[str, Any]] = []
    for ep in range(epochs):
        ep_items = list(items)
        random.Random(args.seed + ep).shuffle(ep_items)
        schedule_pairs.extend(ep_items)

    total_opt_steps = max(1, math.ceil(len(schedule_pairs) / grad_accum))
    warmup_steps = max(1, int(round(total_opt_steps * warmup_ratio)))
    print(
        f"pass 2/2: DPO train {len(schedule_pairs)} pair-steps | epochs={epochs} "
        f"grad_accum={grad_accum} opt_steps={total_opt_steps} lr={base_lr} beta={beta} rpo_alpha={rpo_alpha}",
        flush=True,
    )

    log_entries: list[dict[str, Any]] = []
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    accum_metrics: dict[str, list[float]] = {
        "loss": [],
        "dpo_loss": [],
        "margin": [],
        "chosen_delta": [],
        "rejected_delta": [],
        "reward_acc": [],
    }
    train_start = time.perf_counter()
    for i, item in enumerate(schedule_pairs, start=1):
        c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
        c_lbl = torch.tensor([item["chosen_labels"]], dtype=torch.long, device=device)
        r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
        r_lbl = torch.tensor([item["rejected_labels"]], dtype=torch.long, device=device)

        pi_c_sum = sequence_logp(model(input_ids=c_ids).logits, c_lbl, average=False)
        pi_c = (pi_c_sum / max(1, item["chosen_sup"])) if average_logp else pi_c_sum
        pi_r = sequence_logp(model(input_ids=r_ids).logits, r_lbl, average=average_logp)
        ref_c = torch.tensor([item["ref_c"]], dtype=torch.float32, device=device)
        ref_r = torch.tensor([item["ref_r"]], dtype=torch.float32, device=device)
        chosen_nll = -pi_c_sum / max(1, item["chosen_sup"])

        terms = dpo_loss_terms(
            pi_c,
            pi_r,
            ref_c,
            ref_r,
            beta=beta,
            rpo_alpha=rpo_alpha,
            chosen_nll=chosen_nll,
        )
        (terms["loss"] / float(grad_accum)).backward()

        for k in accum_metrics:
            accum_metrics[k].append(float(terms[k].item()))

        is_boundary = (i % grad_accum == 0) or (i == len(schedule_pairs))
        if is_boundary:
            lr_now = _cosine_lr(opt_step, total_opt_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            entry = {
                "step": opt_step,
                "lr": lr_now,
                **{k: round(sum(v) / len(v), 6) for k, v in accum_metrics.items() if v},
            }
            log_entries.append(entry)
            print(
                f"  step {opt_step}/{total_opt_steps} loss={entry['loss']:.4f} "
                f"dpo={entry['dpo_loss']:.4f} margin={entry['margin']:.4f} "
                f"acc={entry['reward_acc']:.3f} lr={lr_now:.2e}",
                flush=True,
            )
            for v in accum_metrics.values():
                v.clear()

    train_seconds = round(time.perf_counter() - train_start, 3)
    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "config.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (out_dir / "train_log.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in log_entries),
        encoding="utf-8",
        newline="\n",
    )
    run_meta = {
        "status": "completed",
        "kind": "on_policy_dpo",
        "model": model_id,
        "model_revision": revision,
        "init_adapter": str(args.init_adapter),
        "pairs_file": str(pairs_path),
        "pairs_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
        "n_pairs_raw": len(raw_pairs),
        "n_pairs_used": len(items),
        "dropped_long": dropped_long,
        "mask_sources": sorted(mask_sources),
        "epochs": epochs,
        "grad_accum": grad_accum,
        "steps": opt_step,
        "lr": base_lr,
        "beta": beta,
        "rpo_alpha": rpo_alpha,
        "average_logp": average_logp,
        "final_loss": log_entries[-1]["loss"] if log_entries else None,
        "final_dpo_loss": log_entries[-1]["dpo_loss"] if log_entries else None,
        "final_reward_acc": log_entries[-1]["reward_acc"] if log_entries else None,
        "final_margin": log_entries[-1]["margin"] if log_entries else None,
        "train_seconds": train_seconds,
        "total_seconds": round(time.perf_counter() - t0, 3),
        "env_version": ENV_VERSION,
        "tool_impl_version": TOOL_IMPL_VERSION,
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3) if torch.cuda.is_available() else None,
        "load_meta": load_meta,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "seed": args.seed,
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"DPO DONE: steps={opt_step} final_loss={run_meta['final_loss']} margin={run_meta['final_margin']} acc={run_meta['final_reward_acc']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
