"""Print a token-level view of one SFT sample and its exact assistant loss mask.

Uses the shared ``ailab.chat_protocol`` pipeline (same ``tools``,
``ModelProfile`` / ``enable_thinking=False``, and ChatML offset-mapping mask as
``train_sft_qlora.py``), plus runs ``protocol_replay_check``.

Example:
    python scripts/visualize_loss_mask.py \
        --dataset ../Data/batch3_training/pst-ref.jsonl --index 0 \
        --config configs/sft_9b_qlora.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.chat_protocol import (  # noqa: E402
    profile_from_config,
    protocol_replay_check,
    tokenize_with_assistant_mask,
)
from ailab.model_loader import load_tokenizer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--config", default="")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--max-tokens", type=int, default=0)
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config:
        import yaml

        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not args.tokenizer and cfg.get("model"):
            args.tokenizer = str(cfg["model"])
        if not args.revision and cfg.get("revision"):
            args.revision = str(cfg["revision"])
    if not args.tokenizer:
        parser.error("provide --tokenizer or --config")

    rows = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not 0 <= args.index < len(rows):
        raise SystemExit(f"index {args.index} out of range (0..{len(rows) - 1})")
    row = rows[args.index]
    profile = profile_from_config(cfg if cfg else args.tokenizer)
    tokenizer = load_tokenizer(args.tokenizer, revision=args.revision or None)

    tok_res = tokenize_with_assistant_mask(
        tokenizer,
        row.get("messages") or [],
        tools=row.get("tools") or None,
        profile=profile,
    )
    replay = protocol_replay_check(tokenizer, row, profile=profile)
    input_ids = tok_res["input_ids"]
    mask = tok_res["assistant_masks"]
    limit = args.max_tokens or len(input_ids)
    print(
        f"sample_id={row.get('sample_id')} tokens={len(input_ids)} "
        f"supervised={tok_res['supervised_tokens']} "
        f"mask_source={tok_res['mask_source']} replay_ok={replay['ok']}"
    )
    if replay["errors"]:
        print("REPLAY ERRORS:", replay["errors"])
    for index, token_id in enumerate(input_ids[:limit]):
        token = tokenizer.decode([token_id], skip_special_tokens=False)
        flag = "LOSS" if index < len(mask) and int(mask[index]) else "    "
        print(f"{index:5d} {flag} {token_id:8d} {token!r}")
    return 0 if replay["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
