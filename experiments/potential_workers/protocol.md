# Optional work under a single-slot budget

This is a local design record written before computing localization scores.
It has no independent timestamp. The snapshots were used in earlier experiments.
The localization instances and selection rule here are new.

**Question.** Given a real Python test name, which source file deserves
inspection first? This isolates the decision before creating a worker.
The result is a search metric. It gives no repair score or evidence of
general model improvement.

**Population.** Use the three Python release trees pinned in
[the field trial](../field_trial/sources.py). Use scikit-learn for development.
Report pandas and SymPy separately as evaluation sets. Never import or execute
a target. Parse Python test files using the AST. Take module-level explicit
absolute imports of symbols from the package. Keep test functions that call
such a symbol directly and point to a unique file among the indexed modules.
Use the function name only, dropping the test prefix and splitting case and
underscores. Do not feed the import statement, test file path or target label
to the scheduler. Include the names that coincide with the tested symbol and
report a sensitivity analysis removing such cases. Distinct test files are
the unit of resampling. Cap the sample at one function per test file chosen
by minimum SHA-256 of relative test path and function name.

**Alternatives.** One question per production Python file, excluding test
trees, test modules and package initializers. Describe a file with its relative
path and top-level function and class names, split consistently and clipped
to 1,024 UTF-8 bytes. Such names are a static index and do cost CPU to
extract. Generate no worker output. If more than 1,000 files qualify, select
the first 1,000 by hash of relative path before inspecting test labels. Log
omissions. Use one slot, identical catalogues and at most one or three
inspections. Compare hash order, raw term overlap, BM25 with k1=1.2 and
b=0.75, and the production optional selector with equal cold costs. Each
policy sees exactly the same data. Ties use hash order. The primary metric
is top-one file recall. Top-three recall is secondary. Report paired
differences from BM25 with 10,000 percentile bootstrap draws over test files,
seed 82731. No selecting the best comparator after seeing outcomes.

**Interpretation.** Direct imports are a proxy for relevant implementation
files. Re-exports, aliases and helpers may make this proxy imperfect. Multiple
tests can target the same module. Results describe these snapshots. No new
statistical claim about coding agents follows from this evaluation. Any
changes informed by evaluation scores require a new evaluation set.

## Freeze after development and before the two evaluation runs

The first heuristic (fraction of overlapping unique terms per question)
ranked 42 of 135 scikit-learn files first versus 60 with BM25. Replace the
lexical component with BM25 and a bonus for each distinct matching adjacent
pair equal to the smaller of the two inverse document frequencies. Preserve
order after identifier splitting. Retain novelty, file overlap and cost in
the live policy. This revision ranked 62 first and 71 in the first three on
development. Freeze this rule for both remaining projects. Store the initial
heuristic as an additional diagnostic alongside all three controls.
