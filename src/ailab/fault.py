"""Deterministic tool-layer fault injection (SPEC v0.1 §6).

A fault spec is ``{"tool": str, "mode": str, "attempts": int}``.  The first
``attempts`` calls to that tool trigger ``mode``; each trigger decrements the
remaining counter.  There is no randomness anywhere.
"""
from __future__ import annotations


class FaultInjector:
    """Deterministic per-spec countdown of injected tool faults."""

    def __init__(self, fault_specs=None) -> None:
        self._specs: list[dict] = []
        for spec in fault_specs or []:
            if not isinstance(spec, dict):
                continue
            try:
                remaining = int(spec.get("attempts", 0))
            except (TypeError, ValueError):
                remaining = 0
            if remaining <= 0:
                continue
            self._specs.append(
                {
                    "tool": spec.get("tool"),
                    "mode": spec.get("mode"),
                    "remaining": remaining,
                }
            )

    def check(self, tool: str) -> str | None:
        """Return the fault mode for this call, or ``None`` if healthy."""
        for spec in self._specs:
            if spec["tool"] == tool and spec["remaining"] > 0:
                spec["remaining"] -= 1
                return spec["mode"]
        return None
