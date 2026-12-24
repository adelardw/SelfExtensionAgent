# Coupled comparison of component-level search

The task is one three-function Python module. Compare serial whole-draft repair (solo),
four independent full drafts (flat), composition and local repair with the current source
(broadcast), and the same controller with only check labels and direct input signatures
(selective). A deterministic observer decides to recompose, repair upstream or restart.
All arms see the specification and public tests. Each has at most four proposal calls,
24 executable checks including the final public check, $0.006 and 36,000 tokens
(9,000 and $0.0015 per proposal), low effort, same routed Qwen3.5 9B.
A common proposal is physically generated once and charged to each arm consuming it.
Dispatch independent workers with two global slots. No retry of failed proposals.
Keep failures in the denominator. No use of private tests until all selections freeze.

Use all nine previous component tasks as development diagnostics. Report fresh tasks separately.
Unit is the task. Primary descriptive contrast is strict successes of selective vs solo
and flat, with paired wins and losses and a one-sided sign test conditional on non-ties.
Compare broadcast to selective for context cost and score. Report provenance, physical
and attributed costs, and controller paths. A single run and a small purposive suite
cannot establish generality. This is a local design lock. All agents run through
the project's Python harness, with a restricted code-only interface and no shell tools.
This is a component study with isolated sandboxes, separate from the interactive CLI.

One additional ablation (pool) runs composition on precisely the Flat four outputs
and can only act if Flat found no public pass. This isolates assembly from further
generation. Local guards identify estimated dependencies with AST references.
The complete assembled file must pass in a fresh sandbox. The independent scorer
repeats the public and extra tests. Primary comparison uses six new modules.
The small count gives poor power. No claim of independent preregistration.
