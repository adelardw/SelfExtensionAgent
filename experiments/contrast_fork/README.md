# Study I · Does a repair policy transfer to another corpus?

[Prospective local design](protocol.md) · [Screen](screen.json) · [Assignments](plan.json) · [Sealed receipts](seal.json) · [Full ledger](assignments.csv) · [Analysis](report.json)

## Data and interventions

The study uses a fixed revision of the [Exercism problem specifications](https://github.com/exercism/problem-specifications/tree/b16732a05e6796c6873c302e6df2a56d5fab140c) under the [MIT license](Exercism.LICENSE). The release contains specifications and assertions written separately from the programs submitted here. This adaptation is a function-level task. It neither evaluates entire repositories nor gives official Exercism scores.

[cohort.py](cohort.py) constructs a public panel and audit split by hashing stable case identifiers. There are 71 eligible exercises and 743 reserved assertions. Screening generated 142 seeds. The repair cohort consists of 70 rejected programs from 50 exercises. Each seed is used in 12 runs. All 840 assignments get a row, irrespective of how much work the controller performs. Fifty exercises, not 840 observations, are the units for the primary test.

| Arm | What changes | Comparison |
|---|---|---|
| A | Owner alone with retries | Baseline for F |
| B | Ordered worker roles sharing a suffix of earlier proposals and public scores | Transcript control |
| C | Same roles with the transcript removed | C minus B estimates removal |
| D | Sibling evidence enabled | D minus C tests the channel policy |
| E | Parent evidence enabled and depth limit raised from one to three | E minus D tests a combined change |
| F | Edit-local evolution and trial/lineage history enabled during joint selection | F minus E measures that combination |

No policy receives the other policies' results. Ordinary owner feedback is available even when optional diagnostic cards are masked. The common request ceilings and identical starting draft constrain what the comparison means. One slot per trajectory allows asynchronous sampling across trajectories. Workers within a trajectory share that slot. B uses the existing role scheduler with logical worker identities. It passes up to 1,600 bytes of history before prompt fitting. This only approximates a multi-turn controller. The recorded history attempt does not guarantee that the model received every byte.

The F arm here differs from Relay in studies F–H. Study letters and arm letters are local. Comparison with G is qualitative. The primary estimate, its sampling unit and the architecture differ. The experiments must not be pooled.

## Outcome and uncertainty

Strict credit requires a finished run, live public success, passing the fresh public and withheld grades of the delivered revision, and compliance with every ceiling. The policy cannot read the withheld results. Every observed source is graded once per exercise in fresh isolated processes after sealing. All source strings are untrusted. Do not copy or execute them outside isolation.

For the primary comparison, compute the difference of strict indicators for F and A on each matched pair. Average these differences over rounds and eligible endpoints within each exercise. Average those exercise means with equal weights. Thus a task with both endpoints eligible has the same influence as one with a single eligible endpoint. Within-exercise means are multiples of a quarter. The exact test convolves the two integer shifts for each exercise, counting both signs even for ties. Percentile intervals use 10,000 exercise resamples with replacement. Holm adjustment covers the four secondary comparisons only. Positive results also need positive direction on both endpoints and in both rounds. Sampling variance across independent providers or training runs is unmeasured.

[Accounting note](accounting.md) distinguishes actual recorded usage, conservative reservations for incomplete calls and admission attempts blocked before transport. All spending fields ending in `_e9` and the debit fields use billionths of USD. Interruptions retain the entire reservation. A zero in a usage column of an interrupted row represents unavailable accounting. An interrupted assignment always has zero strict credit.

## Reproduction

From the repository or extracted archive root, use Python 3.11 or later. These commands do not call a model, import the harness or execute proposals.

```sh
python3 -S experiments/contrast_fork/report.py | diff -u experiments/contrast_fork/report.json -
python3 -S experiments/contrast_fork/report.py csv | diff -u experiments/contrast_fork/assignments.csv -
python3 -S experiments/contrast/check.py
```

For isolated regrading only, use the complete repository and its Python environment. Put the exact [upstream archive](https://codeload.github.com/exercism/problem-specifications/zip/b16732a05e6796c6873c302e6df2a56d5fab140c) at `data/eval/contrast-exercism-b16732a.zip`. Its SHA-256 must equal `79d0cdf2b03c369ac2efad0e6d581d68d363d53984b59b642c025f820a7d68a1`. Run `.venv/bin/python -m experiments.contrast_fork.audit grade`. This verifies the seals, rebuilds both panels from the release, then runs the restricted grader and compares its output to the archived grades. The integrity check requires the study's runtime revision. Nondeterminism or timeouts can affect regrading. Preserve differences.

A new paid replication needs a separate checkout with fresh destinations. Preserve existing receipts and locks. The module order is `cohort`, `seed lock`, `seed live`, `run lock`, `run dry`, `run live`, `audit seal`, `audit grade`, `report`. The two live phases require authorized API credit. A replication will sample different programs and can have a different number of eligible states. The archived replay validates the observed cohort size and is deliberately specific to this sample. No external registry authenticates the time of the local plans.

## Additional analyses

[Repetition and provider sensitivity](sensitivity.json) reports how often the two rounds agree and how much the exercise-weighted differences could change if every slot with a failed request or interruption were reassigned an arbitrary binary outcome. For each policy difference, the lower endpoint sets every flagged result on the left to zero and those on the right to one. The upper endpoint reverses these assignments. This bounds outcomes on the flagged slots, conditional on all other outcomes. It does not account for correlated service degradation or feedback into other calls. It is a post hoc sensitivity analysis. Estimated costs alone do not flag a run.

The [archived-candidate analysis](../contrast/availability.json) counts each strict result that no final selection from the opposite arm's observed revisions could reproduce. This is a trajectory comparison. A different sample or a new edit could change the candidate set. The [Lean statements](../contrast/Delivery.lean) check these restrictions explicitly. Both directions are reported. Interrupted pairs have unknown candidate sets and are separate in this analysis.

## Recorded interruption

The original collection stopped after 671 closed trajectories. Five active assignments had a start marker but no closed record. The original reservations summed to USD 0.895291535. The [reconciliation](reconciliation.json) reduced that amount to USD 0.640869145 using the [local refusal rule](accounting.py). This includes USD 0.025 for the five active slots. All five have explicit interruption records, no inferred candidate sets, and zero strict outcomes. The [continuation](resume.py) processed only the 164 unstarted assignments under the original aggregate and per-trajectory limits. The reconciliation file binds the original 671 receipt hashes and the operational code. It was created before opening the reserved tests. The instruction to stop on a budget error was followed by this documented operational amendment. The run is not an uninterrupted execution of the original protocol.

## Two traced examples

On [Pascal’s triangle, adaptive run](runs/pascals_triangle-m3-F1.json), the seed and first worker each passed one of four public cases. The second worker proposed a program that initialized the triangle as an empty list and formed interior entries from adjacent values in the previous row. All four public checks passed. The delivered digest matches the second proposal, which also passed the withheld checks. The [owner run](runs/pascals_triangle-m3-A1.json) reached three public passes and finished with two. The [separate-role control](runs/pascals_triangle-m3-C1.json) also solved it. A useful worker contribution does not identify a causal effect of the message.

Among 137 complete six-arm blocks, 30 included an adaptive success. Only [one](runs/word_count-m3-F1.json) was exclusive to the adaptive arm. The [second draw](runs/word_count-m3-F2.json) failed on the same initial draft. The [overlap table](sensitivity.json) records every arm's exclusive cases, selected after observing outcomes. Comparing one policy to the union of five others grants the union five times the budget. This is a description of overlap, never a competing score.
