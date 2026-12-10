# Audit result (AI pre-audit)

> **This is an AI pre-audit, not a human audit. It does not satisfy the M1 human gate.**

- Reviewer: ChatGPT (user-run; model not specified)
- Cases: 60; completed: 60; missing: 0
- Diagnostic gate calculation: **PASS** (table A human-vs-Verifier and human-vs-expected both >= 90%; table B >= 90%; complete form; no Verifier error)
- Human-gate eligible: **NO**
- Kill criterion: **not triggered** (table A < 85%; table B < 85%)

## Agreement

| subset | human vs expected | human vs Verifier |
|---|---|---|
| Table A (references) | 35/35 = 100.0% (Wilson 95% 90.1–100.0%) | 35/35 = 100.0% (Wilson 95% 90.1–100.0%) |
| Table B (mutants) | 25/25 = 100.0% (Wilson 95% 86.7–100.0%) | 25/25 = 100.0% (Wilson 95% 86.7–100.0%) |
| Overall | 60/60 = 100.0% (Wilson 95% 94.0–100.0%) | 60/60 = 100.0% (Wilson 95% 94.0–100.0%) |

## Verifier errors on the audit fixtures

None.

## Disagreements with expected outcome

None.

## Disagreements with Verifier

None.
