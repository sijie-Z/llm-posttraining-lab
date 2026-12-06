"""Historical entry point: the v1 audit is superseded by the layered v2 audit.

The v1 report (``reports/verifier_audit.md``) is kept as the pre-Batch-1
baseline.  This module now delegates to :mod:`verifier_audit_v2` so existing
CI commands keep working while producing the v2 evidence.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from verifier_audit_v2 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
