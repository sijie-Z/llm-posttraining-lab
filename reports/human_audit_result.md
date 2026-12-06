# Human audit result

- Reviewer: User (AI-assisted confirmation)
- Cases: 43; completed: 43; missing: 0
- Note: User confirmed the AI pre-audit on 2026-12-06; 43/43; not an independent dual review.
- Gate calculation: **PASS** (table A human-vs-Verifier and human-vs-expected both >= 90%; complete form; no Verifier error)
- Human-gate eligible: **YES**
- Kill criterion: **not triggered** (table A < 85%)

## Agreement

| subset | human vs expected | human vs Verifier |
|---|---|---|
| Table A (references) | 30/30 = 100.0% (Wilson 95% 88.6–100.0%) | 30/30 = 100.0% (Wilson 95% 88.6–100.0%) |
| Table B (mutants) | 13/13 = 100.0% (Wilson 95% 77.2–100.0%) | 13/13 = 100.0% (Wilson 95% 77.2–100.0%) |
| Overall | 43/43 = 100.0% (Wilson 95% 91.8–100.0%) | 43/43 = 100.0% (Wilson 95% 91.8–100.0%) |

## Verifier errors on the audit fixtures

None.

## Disagreements with expected outcome

None.

## Disagreements with Verifier

None.
