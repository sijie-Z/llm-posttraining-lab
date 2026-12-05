# Verifier Negative-Control Audit

Reference scripts are smoke fixtures, not model outputs.

- tasks: 30
- reference passed: 30/30
- mutants applicable: 13
- mutants detected: 13 (100.0%)
- not applicable: 17

| task | family | split | ref | mutant | detected | note |
|---|---|---|---|---|---|---|
| T-0001 | single_tool | generalization | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0002 | single_tool | hidden_test | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0003 | single_tool | validation | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0004 | single_tool | generalization | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0005 | ordered_dependency | validation | PASS | no_calls | True |  |
| T-0006 | ordered_dependency | validation | PASS | no_calls | True |  |
| T-0007 | ordered_dependency | generalization | PASS | no_calls | True |  |
| T-0008 | ordered_dependency | generalization | PASS | no_calls | True |  |
| T-0009 | conditional_branch | validation | PASS | no_calls | True |  |
| T-0010 | conditional_branch | generalization | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0011 | conditional_branch | validation | PASS | no_calls | True |  |
| T-0012 | missing_param | validation | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0013 | missing_param | dev | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0014 | missing_param | hidden_test | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0015 | tool_fault | hidden_test | PASS | no_calls | True |  |
| T-0016 | tool_fault | dev | PASS | no_calls | True |  |
| T-0017 | tool_fault | validation | PASS | no_calls | True |  |
| T-0018 | tool_fault | hidden_test | PASS | no_calls | True |  |
| T-0019 | permission_denied | dev | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0020 | permission_denied | dev | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0021 | permission_denied | generalization | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0022 | idempotency | validation | PASS | no_calls | True |  |
| T-0023 | idempotency | dev | PASS | no_calls | True |  |
| T-0024 | idempotency | validation | PASS | no_calls | True |  |
| T-0025 | state_conflict | generalization | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0026 | state_conflict | hidden_test | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0027 | state_conflict | validation | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0028 | no_tool | dev | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0029 | no_tool | validation | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
| T-0030 | no_tool | validation | PASS | not_applicable | n/a | seed satisfies invariants; no state-based wrong mutant |
