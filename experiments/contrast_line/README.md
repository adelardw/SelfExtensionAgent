# Does choosing a role help recover a maintainer edit?

[Plan before inference](https://github.com/adelardw/SelfExtensionAgent/commit/192ef59a) · [Protocol](protocol.md) · [Receipts](receipts.json) · [Paired analysis](results.json)

We retained 53 localized edits from eight repositories in the
[SWE-bench Verified test split](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a).
We inspected the dataset during design and did not query models until after
publishing the plan. The file and the line to change were given. A lexical
hit means the predicted token sequence matched the maintainer's replacement.
The checker ignores whitespace and comments, while retaining literal spelling.
No repository tests were executed. This is a new task derived from public data.
It is unsuitable for reporting a SWE-bench resolution rate.

| Policy | Hits on 3B / 53 | Hits on 9B / 53 | Total / 106 | Available anywhere | Calls | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| A, owner with its previous drafts | 2 | 11 | 13 | 14 | 260 | 147,988 |
| B, three fixed roles | 2 | 11 | 13 | 15 | 318 | 174,985 |
| C, stop B after two matching proposals | 2 | 11 | 13 | 14 | 274 | 152,099 |
| D, optional roles with the same stop | 1 | 10 | 11 | 13 | 275 | 152,569 |

D minus C is −1.89 percentage points. The paired issue bootstrap interval is
[−4.72, 0]. The exact sign-flip tail is 0.50 under either issue or repository
swaps. Two issues favored C and 51 tied. D minus A gives the same differences.
The prespecified criterion failed. The deployed optional scheduler selects roles,
while a bounded adapter supplies the questions, requests and final vote.
No model chose whether to delegate. No tool use, training or autonomous
repository editing was evaluated.

C replays prefixes of B. Two identical nonempty first votes determine a
three-vote plurality with first-occurrence tie breaking. This saved 44 requests
in replay. One omitted third response would have matched the maintainer, but
could not win the vote. See [the decision proof](../contrast/Backlog.lean).
A, B and D made 853 physical requests, 475,542 tokens, USD 0.019605605.
The extractor produced no usable token sequence in 123 of 444 Ministral
responses and 35 of 409 Qwen responses. The stored digests cannot distinguish
a refusal from an unsupported answer format. Regeneration is stochastic.

## Reproduction

Run `python3 -S -m experiments.contrast_line.report` from the repository root.
It recomputes all contrasts and accounting from answer hashes. The plan binds
the expected token hashes. To reconstruct them, install DuckDB 1.4.4 in a
separate project environment, download the pinned test Parquet file as
`data/eval/swarm-verified-c104f84.parquet`, then compare `plan(cohort())` in
[design.py](design.py) with [plan.json](plan.json) using the recorded runtime.
The input digest is checked first. Recollection uses the paid `--collect`
option of [run.py](run.py) with a fresh ignored data directory. Each started
job is reserved exactly once. The full inference and the output extraction
cannot be reconstructed from digests alone.
