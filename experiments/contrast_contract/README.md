# A clearer contract changes acceptance more than delivery

[Protocol fixed before collection](https://github.com/adelardw/SelfExtensionAgent/commit/be2fc5a8) · [Plan](protocol.md) · [Receipts](receipts.json) · [Results](results.json) · [Rechecks](grades.json)

The intervention was motivated by the [failed-worker study](../contrast_return/README.md).
Its 68 exercises were disjoint from that study but reused from [Study I](../contrast_fork/README.md).
Each endpoint received a fresh task and two examples, with one attempt per arm.
One prompt says to use the standard library. The other adds guidance about
permitted modules and operations in this evaluator. The sandbox and acceptance
tests stayed fixed. The advice is a bounded summary, not an exhaustive contract.

| Endpoint and prompt | Static admission | Two public passes | Strict hits | Tokens |
|---|---:|---:|---:|---:|
| Ministral generic | 41 | 15 | 12 | 49,007 |
| Ministral explicit | 63 | 28 | 16 | 57,989 |
| Qwen generic | 50 | 38 | 31 | 61,533 |
| Qwen explicit | 52 | 38 | 27 | 70,918 |

Each row covers 68 exercises. The declared primary endpoint increased by 17.65
points (paired 95% bootstrap interval 10.29 to 25.00, exact p = 0.0000302).
The strict difference was zero (interval −6.62 to 6.62, p = 1). The aggregate
obscures four additional hits on Ministral and four fewer on Qwen. These are
descriptive subgroup differences. There was no equivalence test.

Public offers increased from 53 to 66. Offers failing the complete panel
increased from 10 to 23, canceling the entire gain. One generic Qwen request
returned HTTP 429 and counts as a failure. The 272 attempts used 239,447
metered tokens and USD 0.015802554, with conservative debit USD 0.017302554.
Run `python3 -S -m experiments.contrast_contract.report` for offline reconstruction.
