# Checked ownership changes and optional inspection selection

## Protocol

These are two separate tests. The graph test asks whether the structural checker accepts exactly the valid moves. The retrieval test asks whether paying for a second model improves the first inspection. Neither outcome measures completed repairs.

* Enumerate every parent assignment with one fixed root on five labels. For each rooted tree and each move of a non-root vertex to any owner, compare the runtime check with an independent walk from the proposed owner in the **original** tree. Count no-ops as structurally valid. Separately test a chain and a star of 10,000 nodes with sufficient depth allowance. No workers or models run in the scale check.
* Use the [existing file localization benchmark](../potential_workers/README.md) on pandas and SymPy. Freeze the first 24 queries by sorted ID per project with at least two eligible candidates. Use the same ordered options for all three policies. Take up to three affordable non-isolated candidates within 15% of the leading local score. The target need not be reachable.
* Primary outcome is exact reference file at rank one on all 48 cases. Track improvements and regressions relative to local order. Each remote policy gets at most one call per case and a separate ceiling of USD 0.015. The local policy costs zero inference. Alternate remote order by row. Keep the local choice on abstention, error, probability below 0.60 or margin below 0.15. No retries. Only the test name tokens and candidate descriptions with mode and estimated cost go to the provider. The reference label is withheld.
* This is a fixed diagnostic subset of previously used snapshots. It is not a random sample, independent replication, a timing comparison, or a measure of whole-system quality.

## Runtime

Run `sea code --root . --auto --same-model --swarm-topology "Trace a bug and check the proposed fix"` in a project where autonomous tools are appropriate. The feature makes the following actions available to the model. The scheduler can still work alone.

1. `context {"action":"swarm"}` returns the ownership revision and the visible workers.
2. `context {"action":"bridge","root":"mind-2","query":"input constraints"}` pulls one current public report from the selected branch. The report remains an observation to verify. No durable subscription or change of ownership occurs.
3. `context {"action":"reparent","id":"mind-1","root":"mind-2","version":3}` proposes a move of a whole subtree. Use the actual revision from step 1. Returning it to the caller splits it out again. The new parent can give that worker another task through `resume_agent`.

The [runtime](../../src/coding/topology.py) checks the caller's authority, version, depth, steering, harness compatibility, open work, evidence and public reports. It accepts completed, visible, retained read-only workers. It clears the transferred working sets and preserves the public summaries and evidence. The supervisor and scheduler change together. Failed persistence rolls the change back. This assumes a single scheduler writer per session. A whole batch can be checked by `plan`. The live tool commits one move at a time.

A separate opt-in flag `--swarm-selector jev` or `--swarm-selector liquid` enables cloud tie-breaking for `delegate` with `schedule=select`. It sends the goal and proposed questions to OpenRouter, which may contain project details. It excludes isolated options. The selector cannot change rights or force delegation. It has a three-call and USD 0.001 limit per orchestrator within the session budget. It is incompatible with `--same-model` and local inference. This flag does not change the separate `locate` scanner. Both new flags default to off.

## Structural guarantees

[Lean](Topology.lean) models a total parent function with a fixed root. Python encodes the root self-edge with an empty parent. For a rooted graph and any non-root vertex x, assigning y as the new parent preserves rootedness **if and only if** y cannot reach x along old parent links. A zero-length walk counts. The condition rules out self-parenting.

Two siblings can each move under the other when viewed separately. Both moves at once disconnect the pair from the root. The batch theorem characterizes rootedness by a depth certificate on the **final** graph. Assign zero to the fixed root and require every other vertex to have depth one greater than its parent. The runtime builds levels from the root in linear time and checks the configured depth cap. These structural checks are only one part of admission.

Communication has its own directed graph. A permitted edge between distinct vertices can be added, and any subset of permitted edges remains permitted under the same authorization relation. Cycles are allowed here. The proof assumes a fixed authorization relation. It does not establish Python equivalence, confidentiality of arbitrary reports, progress, or any optimality claim.

[Executable cross-check](audit.py) found no mismatches.

| Check | Result |
|---|---|
| Five named vertices and one fixed root | 125 rooted trees among 625 assignments |
| Every single move, including unchanged owners and self-parent proposals | 1,556 valid and 944 invalid across 2,500 cases |
| Four public vertices, 12 directed channels, in-memory persistence | All 49,152 one-edge toggles across 4,096 states preserved ownership and changed exactly the selected subscription |
| 10,000 vertices | Star to chain, depth overflow, cycle and return to star behaved as expected |

The large case exercises the structural kernel alone. The [integration tests](../../tests/test_swarm_topology.py) exercise the real scheduler with scripted model outputs.

## Decision pilot

[Scored rows](results.json) are computed from the [candidate lists](shortlist.json) and [call records](decisions.jsonl). Each policy made five first-file hits, three on pandas and two on SymPy. Neither remote policy gained or lost a hit relative to the local choice.

| Policy | First hits | Changed first choice | Local fallback | API calls | Tokens | Recorded USD |
|---|---:|---:|---:|---:|---:|---:|
| Local | 5/48 | 0 | — | 0 | 0 | 0 |
| typesafe/jev-1.14 | 5/48 | 7 | 32 | 48 | 28,347 | 0.001094016 |
| liquid/d1-ultra | 5/48 | 2 | 41 | 48 | 12,257 | 0.000514794 |

Both endpoints returned 48 responses without errors. A remote decision can explicitly pick the local leader, so changes and fallbacks need not sum to 48. The reference file appeared among the eligible options in only 7 cases. A perfect reranker could gain at most two hits here.

[Post hoc diagnostic](coverage.json) asks how often the reference appears among the top k files **before** the eligibility filters. These counts bound perfect selection on a wider list. They do not measure actual success with a larger context.

| Queries | First | Top 3 | Top 5 | Top 10 | Top 20 |
|---|---:|---:|---:|---:|---:|
| Fixed 48 | 5 | 11 | 12 | 15 | 18 |
| Other 470 in the same snapshots | 171 | 211 | 229 | 248 | 256 |

A direct import is a proxy for where to investigate. The pilot cannot estimate repair quality or compare entire harnesses. The structural test and this retrieval experiment use different workloads.

## Reproduce

From the repository root, with the project environment active, these commands use no inference.

```sh
(cd experiments/swarm_topology && lean -DwarningAsError=true Topology.lean)
python -m experiments.swarm_topology.audit
python -m pytest -q tests/test_swarm_topology.py
python -S -m experiments.swarm_topology.trial
```

With the [pinned snapshots](../potential_workers/README.md) available, run `python -m experiments.swarm_topology.coverage`. To regenerate the pilot use a disposable copy with no previous output files. Run the trial module with `--prepare` to build the panel. Only `--live` calls the two paid endpoints. Both modes use exclusive output creation. The [version delta](versions.json) lets older offline audits reproduce their original inventories without changing the prior manifests.
