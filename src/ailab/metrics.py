"""Evaluation metrics (SPEC §8).

All formulas are implemented exactly as specified; no estimation of token
costs is performed here (missing token data stays ``None``).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence


def _validate_counts(n: int, c: int) -> None:
    for name, value in (("n", n), ("c", c)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if c > n:
        raise ValueError(f"c={c} must be <= n={n}")


def wilson_ci(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for ``c`` successes out of ``n`` trials.

    center = (p + z^2/(2n)) / (1 + z^2/n)
    half   = z * sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n)
    interval = (center - half, center + half), clamped to [0, 1].

    With ``n == 0`` the interval is the uninformative (0.0, 1.0).
    """
    _validate_counts(n, c)
    if n == 0:
        return (0.0, 1.0)
    p = c / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denominator
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return (lower, upper)


def _validate_nck(n: int, c: int, k: int) -> None:
    _validate_counts(n, c)
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if k > n:
        raise ValueError(f"k={k} must be <= n={n}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator (SPEC §8).

    ``pass@k = 1 - C(n-c, k) / C(n, k)`` where n is the number of trials and c
    the number of successful trials.  Raises ``ValueError`` when ``k > n``.
    """
    _validate_nck(n, c, k)
    total = math.comb(n, k)
    failures_only = math.comb(n - c, k)
    return 1.0 - failures_only / total


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Probability that k sampled trials are all successes (SPEC §8).

    ``pass^k = C(c, k) / C(n, k)``.  Raises ``ValueError`` when ``k > n``.
    """
    _validate_nck(n, c, k)
    total = math.comb(n, k)
    all_success = math.comb(c, k)
    return all_success / total


def percentile(values: Iterable[float | None], q: float) -> float | None:
    """Percentile with linear interpolation between closest ranks.

    Definition used here (the common "linear" convention):
      * sort the numeric values ascending,
      * rank = (len - 1) * q / 100,
      * interpolate between floor(rank) and ceil(rank).

    For example [1, 2, 3, 4] -> p50 = 2.5 and p95 = 3.85.  Empty input (or
    only ``None`` values) returns ``None``.  ``q`` is in [0, 100].
    """
    if not isinstance(q, (int, float)) or isinstance(q, bool) or not 0.0 <= float(q) <= 100.0:
        raise ValueError(f"q must be within [0, 100], got {q!r}")
    data = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    rank = (len(data) - 1) * (float(q) / 100.0)
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)
    if lower_index == upper_index:
        return data[lower_index]
    fraction = rank - lower_index
    return data[lower_index] * (1.0 - fraction) + data[upper_index] * fraction


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _mean_of(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def aggregate(
    results: list[dict],
    k: int = 1,
    trials: int | None = None,
) -> dict:
    """Aggregate per-trial result dicts into a summary (SPEC §8).

    ``results`` must contain one row per trial.  Each row is expected to use the
    harness result schema: ``task_id``, ``passed``, ``tool_calls``,
    ``error_calls``, ``wall_ms``, ``has_fault`` and optional ``tokens_in`` /
    ``tokens_out``.  ``trials`` is the number of trials per task; it is inferred
    from the rows when omitted and must be uniform across tasks.

    Pass@k / Pass^k are averaged over tasks (each task contributes its own
    unbiased estimator).  Token averages are ``None`` when no trial reported
    token data; values are never estimated.
    """
    rows = list(results or [])
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if trials is not None and (not isinstance(trials, int) or isinstance(trials, bool) or trials < 0):
        raise ValueError(f"trials must be a non-negative integer, got {trials!r}")

    groups: dict[str, list[bool]] = {}
    for row in rows:
        groups.setdefault(str(row.get("task_id", "")), []).append(bool(row.get("passed")))
    sizes = [len(group) for group in groups.values()]
    if trials is None:
        trials = sizes[0] if sizes else 0
    if sizes and any(size != trials for size in sizes):
        raise ValueError(
            f"unbalanced results: per-task trial counts {sorted(set(sizes))}, expected {trials}"
        )
    if groups and k > trials:
        raise ValueError(f"k={k} must be <= trials={trials}")

    n = len(rows)
    successes = sum(1 for row in rows if bool(row.get("passed")))

    if groups:
        pass_at = sum(pass_at_k(trials, sum(group), k) for group in groups.values()) / len(groups)
        pass_hat = sum(pass_hat_k(trials, sum(group), k) for group in groups.values()) / len(groups)
    else:
        pass_at = None
        pass_hat = None

    fault_rows = [
        row for row in rows if bool(row.get("has_fault") or row.get("fault_injection"))
    ]
    recovery_rate = (
        sum(1 for row in fault_rows if bool(row.get("passed"))) / len(fault_rows)
        if fault_rows
        else None
    )

    wall_values = [_number(row.get("wall_ms")) for row in rows]
    tokens_in = [_number(row.get("tokens_in")) for row in rows]
    tokens_out = [_number(row.get("tokens_out")) for row in rows]
    tokens_reported = sum(
        1
        for value_in, value_out in zip(tokens_in, tokens_out)
        if value_in is not None or value_out is not None
    )

    return {
        "n": n,
        "num_tasks": len(groups),
        "trials": trials,
        "k": k,
        "successes": successes,
        "success_rate": (successes / n) if n else None,
        "success_ci95": list(wilson_ci(successes, n)) if n else None,
        "pass_at_k": pass_at,
        "pass_hat_k": pass_hat,
        "avg_tool_calls": _mean_of([_number(row.get("tool_calls")) for row in rows]),
        "avg_error_calls": _mean_of([_number(row.get("error_calls")) for row in rows]),
        "recovery_rate": recovery_rate,
        "recovery_trials": len(fault_rows),
        "p50_ms": percentile(wall_values, 50),
        "p95_ms": percentile(wall_values, 95),
        "avg_tokens_in": _mean_of(tokens_in),
        "avg_tokens_out": _mean_of(tokens_out),
        "tokens_reported": tokens_reported,
    }
