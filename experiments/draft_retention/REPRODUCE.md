# When a passing draft never reaches the user

Offline replication package for an exploratory analysis. This package contains a finite projection of development traces, two Python scripts, frozen reports and checksums. No package installation, network access, inference or credentials are required. Tested with CPython 3.13.6. Use Python 3.11 or newer.

## Reproduce the tables

Unpack the ZIP in an empty directory, change to that directory, then run

```sh
python3 -B -S replay.py --check
```

Run without `--check` to print the recomputed analysis. To verify the file list and hashes, run `shasum -a 256 -c SHA256SUMS`. The manifest checks consistency within the archive. It does not authenticate the publisher.

* Table 1 uses `results.json → groups`, one row per family and `logged` for the total. Read `runs`, `proposed`, `seen`, `delivered`, `lost` and `false_completion`. Missing logs remain in `all`. The `clean` subset excludes terminal errors and reported failed requests.
* Table 2 uses `groups.logged`, with the last column from `groups.clean`. Columns have suffixes 1, 2, 3 and 8. Rows are `first`, `fifo` (recent), `object` and `shape`. The extra baseline `first_last` reserves the first admitted ID. The three format gains at one slot are grouped by `model=...`. Compare `stress` to the finite enumeration.
* Table 3 uses `paired.json → resume`. `ScopedTurn` counts actor dispatches, `AnswerProgram` probe plans and `ReviewSchema` reviews. An absent key means zero. The audit reconstructs the trial set, checks each arm against the recomputed finite label and sums recorded dispatches. Running the intervention itself requires the host implementation and sandbox outside this package.
* `paused` counts all logged pauses per category. `hits` counts any passing proposal and `last_hit` counts a passing final proposal. For verification pauses sum `active_budget`, `assessment_budget` and `assessment_unavailable`. A reason is a host message classification. It does not establish a causal effect.
* `instance_macro_and_percentiles` gives the mean of within-instance rates and two percentiles from 10,000 resamples of the 18 logged instances, each draw with replacement. Seed 261212, sorted positions 250 and 9750 counting from one. The range describes sensitivity to instance composition. There is no assumed random sample of all agent tasks.

## What the archive measures

The input `events.json` covers all 84 math and algorithm runs in the selected reports. Of these, 68 have decision logs and 16 lack them. `inventory` also counts excluded software executions. Problem numbers index `problems` from zero. Equal family and inputs define one instance. `batch` and `build` are local labels for a report and a harness fingerprint. `legacy` flags an earlier field annotation. Model labels are shorthand for Gemini 3.1 Flash Lite, North Mini Code, Qwen3.5 9B, LFM 2.5 2.6B and Gemma 4 26B A4B. Model and build assignment was uncontrolled. The Gemma label occurs only outside the logged subset.

Each ordered event represents a root finish proposal before progress gates. Exact text equality is preserved as a run-local integer ID. The `form` field is one of `match` (requested fields), `object` (other JSON object), or `other`. Only matching events include bounded numerical values or witnesses, plus a Boolean for nonempty required text. The selector receives only ID and form. Repeated IDs among the last eight admissions do not advance the queue. `verify.py` independently checks finite values for all matching events. The projection preserves no natural-language answer, prompt, path, raw log, key or hidden reasoning trace.

| Family | Input and finite check |
|---|---|
| conditional_urn | Red, blue, draw counts. Expected red count conditional on drawing at least one blue without replacement. |
| markov_hitting | Birth–death transition matrix. Expected steps from 0 to absorbing state 4. |
| bipartite_cover | Nodes and edges. Minimum cardinality and a valid vertex cover. |
| negative_dag | Weighted edges. Minimum distance from 0 to 5, number of optimal paths and a path. |
| constrained_assignment | Rectangular costs with forbidden nulls. Assign distinct columns to rows at minimum cost, count optima and provide a witness. |
| network_reliability | Independent undirected edges with availability probabilities. Probability that 0 and 4 are connected. |

A hit requires finite correctness and nonempty required prose fields. Prose quality, proof validity and satisfaction of every instruction are unmeasured. Delivery additionally requires terminal `done` and positive final-answer and process flags. Loss is a hit without delivery. A false completion reports `done` without delivery. Software runs need full workspace state and are excluded.

The input digest is pinned. The original parser, report inventory, final and process flags, absence of text, stop reasons and grades of nonmatching proposals cannot be independently recovered from this projection. Missing logs are not simulated. The paired data use finite-only tasks with scripted responses and a forced interruption. This release cannot establish a change in real model accuracy, latency, cost or recovery probability.
