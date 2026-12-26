"""Generate ``FREEZE_MANIFEST_v35.json`` capturing every reproducibility fingerprint.

Hashes code, DB/SOP schemas, model/eval configs, prompts, training pool, and
optionally an EXTERNAL private ``final_test_v2`` directory (without ever
reading or printing any task instruction or answer text!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ailab.executor import ENV_VERSION, TOOL_IMPL_VERSION  # noqa: E402
from ailab.hermes import system_prompt, system_prompt_hash  # noqa: E402
from ailab.interfaces import TOOL_SCHEMAS  # noqa: E402
from ailab.trace_schema import canonical_json  # noqa: E402

CORE_FILES = [
    "src/ailab/store.py",
    "src/ailab/tools.py",
    "src/ailab/executor.py",
    "src/ailab/checks.py",
    "src/ailab/verifier.py",
    "src/ailab/metrics.py",
    "src/ailab/schema.py",
    "src/ailab/interfaces.py",
    "src/ailab/hermes.py",
    "scripts/sample_trajectories.py",
    "scripts/filter_rejection_samples.py",
    "scripts/build_dpo_pairs.py",
    "scripts/train_sft_qlora.py",
    "scripts/compare_runs.py",
    "scripts/audit_task_contracts.py",
    "configs/sft_9b_formal_l4.yaml",
    "configs/eval_qwen38_27b.yaml",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_tree_hash(directory: Path) -> dict:
    files = sorted(p for p in directory.rglob("*.json") if p.is_file())
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(directory).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\n")
    return {"n_json_files": len(files), "tree_sha256": h.hexdigest()}


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default=str(ROOT / "tasks" / "train_balanced_v3"))
    parser.add_argument("--private-test-dir", default="")
    parser.add_argument("--out", default=str(ROOT / "FREEZE_MANIFEST_v35.json"))
    args = parser.parse_args(argv)

    file_hashes = {}
    for rel in CORE_FILES:
        p = ROOT / rel
        if p.is_file():
            file_hashes[rel] = _sha256_file(p)

    prompt_hashes = {}
    for mode in ("minimal", "strong", "fewshot"):
        txt = system_prompt(
            task_id="T-FREEZE",
            role="operator",
            allowed_tools=list(TOOL_SCHEMAS),
            tool_schemas=TOOL_SCHEMAS,
            include_tools=False,
            protocol="qwen3_xml",
            prompt_mode=mode,
        )
        prompt_hashes[mode] = system_prompt_hash(txt)

    manifest: dict = {
        "schema": "freeze-manifest-v3.5-final",
        "git_commit": _git_head(),
        "env_version": ENV_VERSION,
        "tool_impl_version": TOOL_IMPL_VERSION,
        "verifier_version": "verifier-v0.4.1",
        "tool_schema_hash": hashlib.sha256(canonical_json(TOOL_SCHEMAS).encode("utf-8")).hexdigest(),
        "eval_prompt_hashes": prompt_hashes,
        "core_file_hashes": file_hashes,
        "datasets": {},
    }
    train_dir = Path(args.train_dir)
    if train_dir.is_dir():
        manifest["datasets"]["train_balanced_v3"] = _dir_tree_hash(train_dir)
    if args.private_test_dir:
        pt_dir = Path(args.private_test_dir)
        if pt_dir.is_dir():
            manifest["datasets"]["final_test_v2_external"] = _dir_tree_hash(pt_dir)
            manifest["datasets"]["final_test_v2_external"]["location_note"] = "stored outside git workspace"

    out_path = Path(args.out)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path} | commit={manifest['git_commit'][:7]} | env={ENV_VERSION} | datasets={list(manifest['datasets'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
