# Follow-up questions in a bounded team

A parent can use a result without spending another inference call. If the
report leaves a new question, the parent can ask the same worker or commission
a fresh inspection. These choices matter when only one model slot is available.

## Worker lifetime

| State | Action available to the direct parent |
|---|---|
| Proposed | Compare assignments before allocating a node. A deferred assignment is returned to the parent. The [optional queue](../potential_workers/README.md) can retain read-only alternatives across checkpoints. |
| Active | Wait for a result or steer the running branch. A second concurrent resume is rejected. |
| Interrupted, partial or failed | Continue unfinished work within the existing authority and budget. |
| Completed | Use the report. An eligible worker is marked `followup` in the subtask ledger. Its completed descendants remain separate workers. |
| Released | Keep an audit record and short report. This ID can no longer run, delegate, switch profiles or accept steering. |

These are tool calls made by the model during execution. They require no
special chat syntax.

```json
{"tool":"resume_agent","args":{"id":"mind-1","instructions":"Which edge cases does src/parser.py handle?","memory":"auto"}}
{"tool":"context","args":{"action":"release","id":"mind-1"}}
{"tool":"context","args":{"action":"drop_tool","id":"normalise_rows"}}
```

Only ordinary read-only workers can take a new question after completing
their assignment. Isolated reviews, advisers, writable snapshots and pending
proposals stay outside this path. The parent must still have permission.
The controller checks revision, steering, source digests, evidence, deadline,
pause, cancellation and available budget. A changed input calls for a fresh
inspection. An explicit request for independent review also needs a fresh
branch. The text matcher can miss paraphrases.

Each worker can take up to three distinct follow-ups. This is a conservative
default for the experiment. Generation uses the shared budget and retains the
worker's tool restrictions. Retained workers consume no generation slot while
idle. The parent gets a bounded ledger of recent reports, with no access to
another worker's private conversation. Prior reports are unverified.

- `keep` retains the worker's bounded read window.
- `summary` clears old reads and tool observations. The worker keeps the
  previous assignment and report, inherited instructions and evidence links.
- `auto` chooses `summary` if the new question names files disjoint from all
  cached paths. It keeps the window for overlaps or ambiguous requests.
  This heuristic can drop a relevant dependency. Use `keep` for comparisons.

Release proceeds from leaves upward. It clears live state, including scratch
space and private helpers in that view. It preserves the assignment, summary,
evidence references, file hashes, published findings and audit history.
It provides no secure erasure or refund of node and inference budgets.
A worker can also discard its own temporary helper separately. This clears
eligibility for promotion and preserves the creation attempt count. Existing
project tools and installed skills are outside its scope.

## Paired offline replay

Run `python -m experiments.worker_lifecycle.replay` from the repository root.
The real scheduler uses one slot and a three-node ceiling. A deterministic
reader asks for a file only when the requested field is absent from the source
window. Each arm starts from a separate identical initial inspection. The
first question asks for the start field. The second asks for the end field
in either the same file or another. The replay checks every answer.

Only the second worker interaction is measured. Each cell gives model
callback count and total input bytes of compact UTF-8 JSON messages. A single
call uses zero new file reads. Two calls use one. The initial file has either
zero or 1,200 bytes of padding.

| Second source | Padding | Fresh worker | Keep | Summary | Auto |
|---|---:|---:|---:|---:|---:|
| Same | 0 | 2 / 13,730 | 1 / 6,993 | 2 / 13,611 | 1 / 6,993 |
| Different | 0 | 2 / 13,730 | 2 / 14,273 | 2 / 13,611 | 2 / 13,611 |
| Same | 1,200 | 2 / 14,933 | 1 / 8,196 | 2 / 14,814 | 1 / 8,196 |
| Different | 1,200 | 2 / 13,730 | 2 / 16,679 | 2 / 13,611 | 2 / 13,611 |

The unrelated-file case exposed the cost of retaining all reads and motivated
the path heuristic. This is a development fixture. It measures data movement
and call counts with a scripted reader. It excludes parent routing, provider
tokenization, caching, response bytes and real-model accuracy. Generalization
requires new tasks, including dependencies between files and adversarially
stale reports, with independent checks and equal total budgets.
