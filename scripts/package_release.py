"""Package the lab into releases/ with a sha256 checksum (no external deps)."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "releases"
VERSION = "0.3.0"

INCLUDE = ["SPEC.md", "README.md", "PUBLISH.md", "DATASET_CARD.md", "PRIVATE_HIDDEN_TEST.md", "pyproject.toml", "run_cli.py", ".gitignore", ".gitattributes"]
INCLUDE_DIRS = ["src", "tests", "tasks", "scripts", "notebooks", "reports"]
EXCLUDE_PARTS = {".cache", "__pycache__", ".git", "checkpoints", "outputs", "runs", "wandb", "releases", ".venv", "tmp"}


def iter_files() -> list[Path]:
    files: list[Path] = []
    for name in INCLUDE:
        path = ROOT / name
        if path.is_file():
            files.append(path)
    for dirname in INCLUDE_DIRS:
        base = ROOT / dirname
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and not (set(path.relative_to(ROOT).parts) & EXCLUDE_PARTS):
                files.append(path)
    return sorted(set(files))


def main() -> int:
    files = iter_files()
    if not files:
        print("no files to package")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUT_DIR / f"llm-posttraining-lab-v{VERSION}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, path.relative_to(ROOT))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    checksum_path = zip_path.with_suffix(zip_path.suffix + ".sha256")
    checksum_path.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    print(f"packaged {len(files)} files -> {zip_path}")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
