"""Publish the v0.3 benchmark dataset to a Hugging Face dataset repo.

Usage:
    python scripts/publish_hf_dataset.py --dry-run
    python scripts/publish_hf_dataset.py            # needs a write token

Token resolution order:
1. HF_TOKEN environment variable
2. <project>/.cache/hf_token.txt  (one line, no quotes)

Uploaded files (oracle smoke scripts are deliberately excluded):
- tasks/v0.3/*.json
- tasks/v0.3/seeds/*.json
- tasks/manifest.json
- DATASET_CARD.md
- a generated README.md with dataset-card front matter
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
TOKEN_FILE = PROJECT / ".cache" / "hf_token.txt"
DEFAULT_REPO = "llm-posttraining-benchmark-v0.3"

README_TEMPLATE = """---
license: cc-by-4.0
language:
- zh
pretty_name: LLM Post-training Benchmark v0.3
size_categories:
- n<1K
tags:
- llm
- tool-use
- agent-evaluation
- benchmark
- chinese
---

# LLM Post-training Benchmark v0.3

A small, executable, deterministically graded Chinese multi-tool benchmark for
LLM post-training and agent-evaluation research. It simulates an industrial
quality workflow (batch inspection, inspection records, SOPs, reinspection,
batch holds).

- 60 tasks across 9 families total: **52 public** here + **8 private hidden**
  tasks held out of this repository
- 20 public seed states (10 original + 10 v0.3 clones); private seeds are not
  uploaded
- Public splits: train 12 / dev 8 / validation 16 / generalization 16
- Private hidden_test: 8 tasks, not published; only a hash commitment is kept
  in the GitHub repository
- Each task carries machine-checkable `required_invariants`, plus
  `trace_assertions`, `response_rubric` and `safety_rules`
- Layered verifier: state / trace / safety / response / efficiency
- Code, tests and evaluation harness:
  https://github.com/sijie-Z/llm-posttraining-lab

## Files

```
tasks/v0.3/*.json        public task definitions (schema task-v3)
tasks/v0.3/seeds/*.json  public initial state seeds
tasks/manifest.json      task_id / split / template_id / sha256
DATASET_CARD.md          full dataset card
```

Oracle smoke scripts (`tasks/v0.3/smoke.json`) are intentionally **not**
uploaded. The 8 private hidden tasks and their seeds are not in this dataset.

## Limitations

- 52 public tasks + 8 private hidden tasks; not suitable for capability claims.
- The private hidden tasks are private instances of public templates, not a
  completely unseen family.
- The response rubric is deterministic (length / required facts / clarification
  / refusal wording); it is not an LLM judge and does not grade reasoning.
- The domain is synthetic; it does not represent real production QA data.
- Do not use for real production quality decisions.

## License

- Dataset: CC BY 4.0.
- Code: MIT (see the GitHub repository).
"""


def load_token(required: bool = True) -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if required and not token:
        raise SystemExit(
            f"HF token not found. Put a write token in {TOKEN_FILE} "
            "or set HF_TOKEN. Create one at https://huggingface.co/settings/tokens"
        )
    return token or ""


def collect_files() -> list[tuple[pathlib.Path, str]]:
    entries: list[tuple[pathlib.Path, str]] = []
    for path in sorted((ROOT / "tasks" / "v0.3").glob("*.json")):
        entries.append((path, f"tasks/v0.3/{path.name}"))
    for path in sorted((ROOT / "tasks" / "v0.3" / "seeds").glob("*.json")):
        entries.append((path, f"tasks/v0.3/seeds/{path.name}"))
    manifest = ROOT / "tasks" / "manifest.json"
    if manifest.is_file():
        entries.append((manifest, "tasks/manifest.json"))
    card = ROOT / "DATASET_CARD.md"
    if card.is_file():
        entries.append((card, "DATASET_CARD.md"))
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="list files only")
    parser.add_argument("--repo-id", default=None, help="HF dataset repo id")
    args = parser.parse_args(argv)

    files = collect_files()
    if not files:
        print("no dataset files found")
        return 1
    print(f"files to upload: {len(files)}")
    for path, dest in files:
        print(f"  {path.relative_to(ROOT)} -> {dest}")
    print("  (generated README.md with dataset-card front matter)")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0

    token = load_token()
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError:
        print("huggingface_hub is required: python -m pip install huggingface_hub")
        return 2

    api = HfApi(token=token)
    whoami = api.whoami()
    username = whoami.get("name") or whoami.get("user")
    repo_id = args.repo_id or f"{username}/{DEFAULT_REPO}"
    print(f"publishing to {repo_id} as {username}")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    readme = ROOT / "releases" / "hf_dataset_README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(README_TEMPLATE, encoding="utf-8")

    operations = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme))
    ]
    for path, dest in files:
        operations.append(
            CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(path))
        )
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message="v0.3.0: 60-task expansion (52 public + 8 private), train split, dual-review audit",
    )
    print(f"done: https://huggingface.co/datasets/{repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
