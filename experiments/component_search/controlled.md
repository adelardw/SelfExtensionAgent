# Controlled stress test plan

Freeze the diagnostic design before computing summary statistics. This is a local design record. The nine-task pilot is already scored. No generated model responses are involved here.

Four modules with two versions each. Four graph families are independent, chain, diamond and conditional imports. Version 0 precedes version 1. Enumerate all 16 assignments of a planted valid vector and four rotations of local prices 1, 2, 3, 4 per graph. Final price 3. Every world tests a local invariant using the parity of the module and its active transitive imports, against the corresponding parity of the planted bits. Dependency order implies a unique valid assembly. This tests early elimination. Also test a late failure world per graph and rotation where all locals pass and every final fails. Count this negative control separately.

Compare the existing manually ordered prefix DFS, DFS with exact local memoization, and adaptive Swarm under the same prices and caps of 18, 24, 36 and 208. Track completions under each cap, paired discordances, full-budget spent, and mismatches against exhaustive truth. Report every budget and family. Baselines get dependency order for free. All checks use the same local truth tables. No correctness inference about real software from planted outcomes.
