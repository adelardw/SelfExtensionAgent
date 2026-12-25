# Which worker should run next?

A coding session can keep a list of questions without allocating a worker for
each one. The parent can use a previous report, reopen a worker, ask one
new question or finish. The distinction matters with a single generation slot.
The policy operates between model calls. The model still chooses which
operation to request.

## Three lifetimes

| Object | Transitions and limits |
|---|---|
| Worker | A candidate is a short question. Selection can turn it into a live child. Existing interruption, resumption and completion rules apply. A parent can release a finished child permanently and keep its report. |
| Read window | A follow-up can keep recent reads, retain named files only or start from the summary. A parent can archive reads locally and restore them later, or forget them. These operations preserve the report, provenance and audit history. |
| Temporary helper | A proposal is reserved through approval and sandboxed testing. A successful example check admits the helper. The catalogue distinguishes example checks, use and eligibility for reuse. Owners can discard their session helpers. |

These lifetimes have separate controls and shared safety constraints. A private
archive belongs to an eligible completed direct child. It is limited to 256 KiB,
bound to the session, worker and generation, and checked by digest. Resuming
still requires current sources and available budget. Archiving clears live reads
and observations. Forgetting also drops the archive. Neither operation promises
erasure of earlier logs or disk backups. Release clears pending alternatives and
the worker archive. Tool creation and example testing are one operation.
A failed helper never becomes callable. An example check cannot establish general
correctness. Permanent project skills are outside session eviction.

## Model interface

The interactive recursive workflow enables `orchestration.potential_workers`
by default. Set it to false to disable optional scheduling. Explicit evaluations
must opt in. Users can give ordinary chat instructions.

| Model action | Effect |
|---|---|
| `delegate`, default `schedule=now` | Send required work to the existing scheduler. |
| `schedule=queue` | Store up to 64 optional read-only branches in one turn. Identical alternatives in the inventory collapse. |
| `schedule=select` | Optionally add branches, then attempt one affordable candidate. Inspect the result before selecting again. |
| `schedule=clear` | Drop this parent's alternatives. |
| `schedule=locate` | Send a short question without branches. Rank local Python paths and declarations, then request at most one matching inspection. |
| `context` with `action=archive` or `forget` | Manage a retained child's read window by ID. |
| `resume_agent` with `memory=focused` | Retain only exact file paths named in the follow-up. Other choices are `auto`, `summary` and `keep`. |
| `context` with `action=release` or `drop_tool` | Retire a completed direct child or remove a session helper by ID. |

For example, after a failed parser check the parent can submit this turn.

```json
{"action":"delegate","role":"inspect","task":"Localize the parser failure","schedule":"select",
 "branches":[{"mode":"inspect","task":"Check parser token boundaries"},
             {"mode":"review","task":"Check error recovery at end of input"}]}
```

Only the owner sees a preview of up to three options. The inventory survives
checkpoints and is capped at 1,000 questions per session. A change to the goal,
steering, workspace revision, context scope or harness registry invalidates the
ranking. Candidates provide no evidence and reserve no worker slots. Generating
questions still costs parent turns, tokens and storage. The existing permission,
depth, node and budget checks apply to dispatch. Optional scheduling excludes
write and repair assignments. A child can own a separate inventory under the
same global cap.

The heuristic uses BM25 plus a bonus for matching adjacent term pairs. The
bonus is the smaller inverse document frequency of the two terms. Let R be
this relevance score for the goal and latest observation, N the fraction of
new task terms compared with finished siblings of the same mode and context,
and H indicate a path in the parent's evidence. Rank by
`((1 + R) * (1 + N) + 0.5 * H) / estimated mode tokens`.
This estimates topical coverage. It has no calibrated probability of success.

The separate `locate` action uses only the relevance term on an ephemeral
catalogue. It requires local read, search and context authority. It scans at
most 1,000 Python paths in hash order with limits of 8 MB total and 200 kB per
file. It skips nonmatches and already completed current inspections for that
question. It does not import the source. It can miss relevant paths.

## What the experiments measure

**One slot.** [Replay](replay.py) drives the production scheduler with a
scripted parent and deterministic readers. Each worker reads one real file and
returns a result in two callbacks. All policies can inspect up to four files.
Move a marker to each possible file and include one absent case. Every policy
returned the correct result. [Full traces](replay.json) include parent dispatches.

| Worker callbacks | Marker A | B | C | D (cue matches) | Absent | Total |
|---|---:|---:|---:|---:|---:|---:|
| Dispatch all | 8 | 8 | 8 | 8 | 8 | 40 |
| FIFO, stop on evidence | 2 | 4 | 6 | 8 | 8 | 28 |
| Ranked, stop on evidence | 4 | 6 | 8 | 2 | 8 | 28 |

Early stopping explains the aggregate saving. Incorrect cues can delay a
solution. The parent makes more dispatches under serial stopping. No model
ran here, so callback counts cannot be interpreted as token savings.

**File selection.** The [protocol](protocol.md) fixes the comparison after
development on scikit-learn. The evaluator derives a target from explicit
imports in test code and gives the ranker just a test name. Each row samples
at most one function per test file. The [evaluator](localize.py) runs the actual
optional selector with a fixed AST catalogue and equal cold costs. The live
file scanner uses bounded text extraction and can also see test files.
These scores isolate ranking and exclude the scanner, model, repair and stopping
decisions. A direct import is only a proxy for where to investigate.

| Snapshot | Queries | BM25 first | Ranked first | Paired difference in points, 95% bootstrap | BM25 / ranked top three |
|---|---:|---:|---:|---:|---:|
| [scikit-learn, development](sklearn.json) | 135 | 60 | 62 | development | 71 / 71 |
| [pandas](pandas.json) | 189 | 40 | 45 | +2.65 [0.53, 5.29] | 61 / 64 |
| [SymPy](sympy.json) | 329 | 127 | 131 | +1.22 [0, 2.74] | 155 / 158 |

Across the two evaluation snapshots there were ten new first hits and one
lost hit. Excluding exact symbol-name matches leaves 99/425 versus 94/425.
Repeated target modules can make the file bootstrap optimistic. Most queries
still miss on the first choice. These repositories appeared in previous work
and the design record lacks an external timestamp.

An [exploratory calculation](cost.json) stops at the first correct file or a
fixed limit, assuming a perfect recognition oracle and uniform inspection cost.
At three inspections per query, the ranked policy finds 222 files in 1,175
inspections versus 216 in 1,193 for BM25. At ten, the gap shrinks to one hit.
The calculation excludes index building and any cost of deciding when to stop.

**Manuscript sensitivity check.** The [five comparisons](controls.json) reuse
the archived [Study I](../contrast_fork/README.md) runs. They predate this
scheduler. The specified F versus A result is +10.5 exercise-weighted points
with exact p = 0.015625. If all five comparisons with F are treated as one
exploratory family, Holm gives 0.078125 for that pair. The differences versus
B, C, D and E are −1.5, −1, +5 and −0.5 points. This additional analysis
leaves the original primary test intact. It gives little reason to prefer F
over the simpler alternatives. A future study should count parent calls,
use private acceptance tests and compare against a sequential early-stop
control at matched limits on new projects.

## Related designs

[MaAS](https://arxiv.org/abs/2502.04180) studies query-dependent architecture
selection. [AgentDropout](https://aclanthology.org/2025.acl-long.1170/) studies
removing agents during inference. [AgentPrune](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bbc461518c59a2a8d64e70e2c38c4a0e-Abstract-Conference.html)
studies pruning communication. Here a question can persist before a worker
exists, with separate retention rules for context and tools. These papers
provide related designs. We ran no head-to-head comparison against them.

## Reproduction

Run at repository root in the project environment. Only preparing missing
source archives requires network access. The localization and replay scripts
write JSON to standard output. The cost calculation reads the committed ranks.

```sh
python -m pytest -q tests/test_potential_workers.py tests/test_retained_workers.py
python -m experiments.potential_workers.replay
python -m experiments.potential_workers.controls
python -S experiments/contrast/check.py
python -c "from experiments.field_trial.sources import prepare; [prepare(n) for n in ('sklearn','pandas','sympy')]"
for project in sklearn pandas sympy
do
  python -m experiments.potential_workers.localize "$project"
done
python -m experiments.potential_workers.cost
```
