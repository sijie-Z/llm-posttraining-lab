"""Run the lab CLI without installing the package (adds src/ to sys.path)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from ailab.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
