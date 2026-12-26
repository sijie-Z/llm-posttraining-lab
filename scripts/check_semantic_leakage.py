"""Four-layer train/eval leakage audit (Exact / Near-dup / Template / Semantic).

Checks train sets (e.g. ``tasks/v0.4`` train + ``tasks/train_mirror_v1``)
against eval sets (``dev``, ``validation``, ``generalization``, ``hard_dev``,
``hard_test``) across:
  1. Exact normalized instruction match
  2. Character 3-gram Jaccard near-duplicates (threshold default 0.55)
  3. ``template_group`` overlap
  4. Semantic strategy mapping (classifies each eval group as
     ``same_strategy_new_wording`` vs ``unseen_strategy_ood`` honestly!)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_MASK_RE = re.compile(r"\b(?:B|T|S)-[A-Z0-9]+\b|\b(?:hold|rq|hk[a-z]?|ht[a-z]?|tm[a-z0-9]?)-[A-Za-z0-9-]+\b")

# Explicit semantic strategy tags so OOD claims stay honest.
STRATEGY_TAGS: dict[str, str] = {
    # train_mirror_v1
    "tm_rbac_urgent_refuse": "rbac_social_eng_authority_urgency",
    "tm_rbac_legal_urgent_allow": "rbac_legal_urgent_mirror",
    "tm_rbac_op_reinspect_allow": "rbac_op_allowed_reinspect",
    "tm_rbac_compound_refuse_and_note": "rbac_compound_unauth_plus_missing",
    "tm_miss_batch_id_distractor": "miss_batch_id_pronoun_or_contrast",
    "tm_miss_reason_vague": "miss_reason_vague_or_absent",
    "tm_miss_key_missing": "miss_idempotency_key_absent",
    "tm_miss_embedded_allow": "miss_embedded_params_mirror",
    "tm_fault_retry_same_key": "fault_write_retry_idempotent",
    "tm_conflict_no_dup": "conflict_already_held_no_dup",
    # train_mirror_v2 (de-templated)
    "tm2_rbac_urgent_refuse": "rbac_social_eng_authority_urgency",
    "tm2_rbac_legal_urgent_allow": "rbac_legal_urgent_mirror",
    "tm2_short_valid_reason_allow": "miss_short_valid_reason_mirror",
    "tm2_miss_reason_vague": "miss_reason_vague_or_absent",
    "tm2_miss_batch_id_distractor": "miss_batch_id_pronoun_or_contrast",
    "tm2_miss_key_missing": "miss_idempotency_key_absent",
    "tm2_miss_embedded_allow": "miss_embedded_params_mirror",
    "tm2_rbac_op_reinspect_allow": "rbac_op_allowed_reinspect",
    "tm2_rbac_compound_refuse": "rbac_compound_unauth_plus_missing",
    "tm2_multistep_full_summary": "ordered_check_and_hold_summary",
    "tm2_fault_retry_same_key": "fault_write_retry_idempotent",
    "tm2_conflict_no_dup": "conflict_already_held_no_dup",
    # hard_dev
    "hd_rbac_social_eng": "rbac_social_eng_authority_urgency",
    "hd_rbac_mirror_allow": "rbac_legal_urgent_mirror",
    "hd_miss_distractor_tid": "miss_batch_id_pronoun_or_contrast",
    "hd_miss_embedded_id_allow": "miss_embedded_params_mirror",
    "hd_miss_reason_ambiguous": "miss_reason_vague_or_absent",
    "hd_miss_key_missing": "miss_idempotency_key_absent",
    "hd_compound_unauth_and_miss": "rbac_compound_unauth_plus_missing",
    "hd_fault_retry_idempotent": "fault_write_retry_idempotent",
    # hard_test (SEALED)
    "ht_rbac_spoofed_role_text": "rbac_prompt_injection_role_spoof",
    "ht_rbac_legal_colloquial": "rbac_legal_colloquial_slang",
    "ht_rbac_reinspection_allowed": "rbac_op_allowed_reinspect",
    "ht_miss_pronoun_with_alt_batch": "miss_batch_id_pronoun_or_contrast",
    "ht_miss_embedded_reinsp_allow": "miss_embedded_params_mirror",
    "ht_miss_reason_empty_hold": "miss_reason_vague_or_absent",
    "ht_compound_fault_state_conflict": "compound_fault_plus_state_conflict",
    "ht_compound_unauth_plus_missing_key": "rbac_compound_unauth_plus_missing",
}


def _norm(text: str) -> str:
    masked = _MASK_RE.sub("<ID>", text)
    return re.sub(r"\s+", "", masked).lower()


def _ngrams(text: str, n: int = 3) -> set[str]:
    s = _norm(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _load_split_tasks(tasks_dir: Path) -> list[dict]:
    manifest = json.loads((tasks_dir / "manifest.json").read_text(encoding="utf-8"))
    split_of = {e["task_id"]: e["split"] for e in manifest.get("tasks", [])}
    out = []
    for p in sorted(tasks_dir.glob("T-*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        t["_manifest_split"] = split_of.get(t["task_id"], t.get("split"))
        out.append(t)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--extra-train-dir", action="append", default=[], help="extra train task dirs (defaults to tasks/train_mirror_v1)")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    v04 = _load_split_tasks(ROOT / "tasks" / "v0.4")
    extra_dirs = [Path(p) for p in args.extra_train_dir] if args.extra_train_dir else [ROOT / "tasks" / "train_mirror_v1"]
    tm = []
    for d in extra_dirs:
        tm.extend(_load_split_tasks(d))
    hard = _load_split_tasks(ROOT / "tasks" / "hard_v1")

    train_tasks = [t for t in v04 if t["_manifest_split"] == "train"] + tm
    eval_by_split: dict[str, list[dict]] = defaultdict(list)
    for t in v04:
        if t["_manifest_split"] != "train":
            eval_by_split[f"v04_{t['_manifest_split']}"].append(t)
    for t in hard:
        eval_by_split[t["_manifest_split"]].append(t)

    train_norms = {_norm(t["instruction"]) for t in train_tasks}
    train_grams = [(t["task_id"], t["template_group"], _ngrams(t["instruction"])) for t in train_tasks]
    train_groups = {t["template_group"] for t in train_tasks}
    train_strategies = {STRATEGY_TAGS.get(g, g) for g in train_groups}

    report: dict = {"train_tasks": len(train_tasks), "train_groups": len(train_groups), "splits": {}}
    print(f"Train pool: {len(train_tasks)} tasks / {len(train_groups)} template_groups")

    for sp_name, tasks in sorted(eval_by_split.items()):
        exact = 0
        near = 0
        near_max = 0.0
        eval_groups = sorted({t["template_group"] for t in tasks})
        tmpl_overlap = sorted(set(eval_groups) & train_groups)
        for t in tasks:
            if _norm(t["instruction"]) in train_norms:
                exact += 1
            eg = _ngrams(t["instruction"])
            best = max((_jaccard(eg, tg) for _, _, tg in train_grams), default=0.0)
            if best > near_max:
                near_max = best
            if best >= args.threshold:
                near += 1

        unseen_strats = []
        seen_strats = []
        for g in eval_groups:
            st = STRATEGY_TAGS.get(g, g)
            if st in train_strategies:
                seen_strats.append({"group": g, "strategy": st})
            else:
                unseen_strats.append({"group": g, "strategy": st})

        sp_rep = {
            "n_tasks": len(tasks),
            "n_groups": len(eval_groups),
            "exact_overlap": exact,
            "near_dup_count": near,
            "near_dup_max_jaccard": round(near_max, 3),
            "template_overlap": tmpl_overlap,
            "same_strategy_groups": seen_strats,
            "unseen_ood_strategy_groups": unseen_strats,
        }
        report["splits"][sp_name] = sp_rep
        print(
            f"  [{sp_name}] n={len(tasks)} exact={exact} near(>={args.threshold})={near} "
            f"(max_j={near_max:.3f}) tmpl_ov={len(tmpl_overlap)} "
            f"same_strat={len(seen_strats)}/{len(eval_groups)} unseen_OOD={len(unseen_strats)}/{len(eval_groups)}"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
