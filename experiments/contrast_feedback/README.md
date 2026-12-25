# Feedback after a shared first draft

[Design fixed before inference](https://github.com/adelardw/SelfExtensionAgent/commit/7251a924) · [Protocol](protocol.md) · [Results](results.json) · [Receipts](receipts.json) · [Test grades](grades.json)

This study uses 49 additional [Exercism exercises](../contrast_fork/Exercism.LICENSE)
from the same release as Study I, with disjoint exercise identifiers. We used two
public examples per property, with 238 additional cases across the panel. Every
exercise ran on each endpoint. Each pair starts from one paid common draft.
A fresh check on public and withheld examples determines strict delivery.

| Policy | Strict on 3B / 49 | Strict on 9B / 49 | Strict / 98 | Repairs / 56 | Public only | Calls | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, owner retries | 11 | 28 | 39 | 2 | 8 | 205 | 264,051 |
| B, fixed roles | 12 | 31 | 43 | 6 | 8 | 210 | 273,420 |
| C, stop B on public pass | 12 | 31 | 43 | 6 | 8 | 204 | 262,657 |
| D, optional roles and follow-up | 12 | 30 | 42 | 5 | 7 | 204 | 264,846 |

Of the 42 common drafts that passed both examples, 37 also passed the
audit. These outcomes carry over into all arms. The remaining 56 included one
HTTP 429 at seed generation, which counted as a failed draft with no retry
of that request. The replay C omits six suffix calls. The selection rule
keeps the first passing draft so the omitted suffixes cannot change delivery.

D minus C is −1.02 points, with an exercise bootstrap interval [−5.10, 3.06]
and exact p = 1. Two exercises favored D, three favored C and 44 tied.
D minus A is +3.06 points [0.00, 7.14], p = 0.25. We observed one eligible
follow-up and zero strict recoveries after that follow-up. The experiment
cannot estimate a general effect of reopening a worker. It tested the actual
dispatch and retention interfaces under a fixed application controller.

Physical total across A, B and D, counting each seed once, was 423 attempts,
614,539 tokens and USD 0.033295158 metered. The conservative debit including
the uncertain request was USD 0.034795158. The generic prompt allowed the
standard library. The sandbox validator rejected some standard library
imports. This prompted the [crossed diagnostic trial](../contrast_return/README.md).

From the repository root run `python3 -S -m experiments.contrast_feedback.report`.
The original data use the [Exercism MIT license](../contrast_fork/Exercism.LICENSE).
Generated programs are stored as untrusted text keyed by digest. See the
[offline package](../contrast/README.md) for reproduction and grading.
