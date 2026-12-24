# Paired repair pilot

Freeze locally before inference. Use every nonempty solo submission that failed the public
check in the corrected project comparison, keeping repeated projects. Each file is a new
repair task. No private grading data or previous conversations enter the agent. Use the
same Qwen3.5-9B and provider, limits, sandbox and final checks as the project comparison.
Three arms per state, in a seeded random order. No replacements, no manual edits.

* Solo can spend all 16 calls on repair.
* Advice allows one automated consultation after a failed public check.
* Masked also pays for consultation. Omit only the summary from the subtask ledger.
  The same adviser actions are replayed in the second paired arm, including their cost.
  Check delivery after message packing, compare decision inputs and include misses.
  Only one physical execution of the shared prefix of adviser actions is billed.

The intervention changes only what is shown in the ledger. The two continuations
are stochastic. The writer may read, edit and check, with a constrained menu in all arms.
The first call is a check. No authored solutions or model grader. Automatic delegation
remains subject to the live policy. Fresh workspaces have no learning between arms.
Use a one-failure trigger for the pilot, leave the production trigger at two.
Outcome is external acceptance of the final source, keeping all states in the denominator.
Also report public pass, verified finish, actual API use and per-arm resource use including
virtual charges. Compare advice to masked for transmission, and to solo for net value.
Aggregate repeats within a project before the two-sided paired sign flip. Correct both
comparisons using Holm. This is a feasibility study on selected failures, not a held-out
test of an optimized policy. Do not select or enable a production profile from it.
