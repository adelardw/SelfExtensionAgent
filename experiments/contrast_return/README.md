# A failed worker, four continuations

[Design before collection](https://github.com/adelardw/SelfExtensionAgent/commit/83a8b926) · [Protocol](protocol.md) · [Results](results.json) · [Public receipts](receipts.json) · [Independent test grades](grades.json)

This exploratory follow-up uses the 50 failed first worker proposals in D from
the [feedback study](../contrast_feedback/README.md). These span 34 exercises.
Each of the four continuations buys exactly one call on the same endpoint.
A fresh worker knows the role and public test outcomes. A reopened worker also
receives its earlier code. The detailed message includes a restriction reminder
and the static validator's reason where available. We cannot separate these
two components or treat the original 50 failures as new exercises.

| Continuation | Admitted / 50 | Public pass | Strict pass | Tokens |
|---|---:|---:|---:|---:|
| Fresh, generic | 31 | 6 | 3 | 59,743 |
| Fresh, detailed | 38 | 8 | 6 | 61,912 |
| Reopened, generic | 28 | 0 | 0 | 80,209 |
| Reopened, detailed | 41 | 6 | 5 | 82,221 |

Static admission measures whether a metered response passed the pre-execution
check. It includes programs that later failed to run. The detailed message
raised admission by 22.79 exercise-weighted points (Holm p = 0.00317).
The strict difference was +12.50 points (raw p = 0.03125, Holm p = 0.09375).
Restoring code changed admission by −0.74 and strict success by −5.15 points
(Holm p = 1 and 0.25). The adjustment covers both factors and both metrics.
The raw strict counts under detailed versus generic feedback were 10 versus
1 on Ministral and 1 versus 2 on Qwen. Pooling masks this difference.

Of 21 proposals initially rejected by static validation, 13 imported sys.
After reopening with generic feedback, zero of these 21 passed the static
gate. Detailed feedback admitted 13 and five passed the full audit. This
subset analysis is descriptive. All four cells together used 200 calls,
284,085 tokens and USD 0.017323822. No calls were dropped.

Use `python3 -S -m experiments.contrast_return.report` for offline reconstruction.
See [the prevention test](../contrast_contract/README.md) for the next design.
