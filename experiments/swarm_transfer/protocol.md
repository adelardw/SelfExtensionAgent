# Cross-branch transfer pilot

One fixed synthetic input per domain, one run per arm, no answer repair. The objective is executable correctness and total billed input, output, cost and serial wall time including coordination. No significance tests. A small negative result is still a result.

| Arm | Solver input | Charge |
| --- | --- | --- |
| single | Five original snippets | One solve |
| full | Five snippets and two complete reports | Preparation and solve |
| selective | Up to two routed reports, 240 characters each and evidence IDs | Preparation and solve |

Two research workers read the two relevant sources in parallel, compress them and publish them. The solver is a cousin in another subtree following the research subtree. The driver supplies source IDs and assignments. This measures transfer given known dependencies. It cannot measure autonomous routing, discovery, end-to-end software delivery or a general benefit of teams. Full and selective reuse the same two reports for pairing. Each arm gets a fresh stateless request. The two swarm arms are charged the full preparation cost individually. For the actual invoice add only the physical rows. The order alternates by case. Record one completion, rejected generation or verifier failure per arm. Stop on provider failure. No fallback or local inference.

* SQLite compares ordered result rows on ten generated databases.
* Python compares all 150 generated cases to a reference after a constrained syntax check, in the harness sandbox.
* Lean compiles a tactic against one fixed statement under warning-as-error with an axiom check. Only supported tactic syntax is eligible.
* Run six controls before contacting a provider. All three correct examples must pass and all three incorrect examples must fail. A toolchain or sandbox failure invalidates the run.
* Per domain the entire pilot shares admission limits of 45,000 tokens, USD 0.025 and a 300-second timeout. The limits are conservative reservations. Record provider usage. No production data. Raw model outputs are untrusted strings.
