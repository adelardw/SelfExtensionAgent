# Choosing and Repairing Code Under a Fixed Budget

[Manuscript](paper.pdf) · [Technical supplement A–H](supplement.pdf) · [LaTeX](paper.tex) · [Initial design](protocol.md) · [Disjoint follow-up](replication.md) · [Prospective check](prospective.md) · [Architecture](../../docs/adr/0007-foundational-swarm.md)

The first three studies isolate one controller decision. A single model proposes up to three programs in a fixed order. The controller can open another draft, reveal a reference answer, deliver or abstain. A full panel match and a strict success are separate events. The latter requires an additional audit. The controller has no access to the audit outcomes.

## Extensions and replication

The [manuscript files](../../output/pdf/swarm-journal-manuscript.zip) and
[offline archive](../../output/pdf/swarm-journal-replay.zip) serve different
purposes. See the [editorial checklist](journal.md) for what remains.

| Study | Matched comparison | What the comparison measures |
|---|---|---|
| [Localized edits](../contrast_line/README.md) | 11 vs 13 of 106 | Adaptive vs stopped fixed roles, lexical match only |
| [Execution feedback](../contrast_feedback/README.md) | 42 vs 43 of 98 | Same comparison with independent program checks |
| [Worker recovery](../contrast_return/README.md) | 11 vs 3 of 100 | Detailed vs generic feedback on earlier failures, exploratory |
| [Sandbox contract](../contrast_contract/README.md) | 43 vs 43 of 136 | Explicit vs generic constraints on exercises reused from I |

Each linked protocol has a commit preceding collection. Later studies respond
to earlier results. Keep their denominators separate. The extensions used
1,748 physical attempts including two rate limits, 1,613,613 tokens and
USD 0.086027139 in recorded charges. Shared seeds and replayed control
prefixes count once. The [queue analysis](queue_cost.py) separately replays
Study I with 10,000 shared orders per budget. It assumes order-invariant
outcomes and reserves a full run before starting each assignment.
[Lean results](Backlog.lean) cover admission, early voting and audit counts.

Run `python3 -S experiments/contrast/check.py` from the extracted archive
to check the records offline. The full checkout can rebuild the archives
with `python3 -S experiments/contrast/bundle.py replay.zip` and
`python3 -S experiments/contrast/submission.py manuscript.zip` to new paths.
Only in the full development environment with a working OS sandbox, run
`.venv/bin/python -m experiments.contrast.regrade --sandbox` to repeat the
193 graded exercise–program checks. This optional step executes untrusted
generated code inside the project sandbox. Never run candidate text directly.

## A rejection connects the original nine studies

The remaining studies change the next proposal. They share the original one-slot requirement and prohibit training or a second model within a trajectory. They use different failure populations. D, F, G, H and I replay the first rejected write into a fresh coding workspace, then use live inference through the production repair loop. E controls the content of a single additional request. The controller never receives withheld outcomes.

| Study | Question | Design and receipts |
|---|---|---|
| A–C | Can we spend less on the same ordered decision? | [Initial](protocol.md), [follow-up](replication.md), [online](prospective.md) |
| D | Does enabling workers help after both endpoints failed, or on independent challenge defects? | [Protocol](../contrast_repair/protocol.md), [report](../contrast_repair/report.json), [records](../contrast_repair/runs) |
| E | Does a failure-specific example outperform a fixed example, a fresh attempt and full draft history? | [Protocol](../contrast_peer/protocol.md), [report](../contrast_peer/report.json), [decisions](../contrast_peer/blocks) |
| F | What happens when we admit a feasible pair, cancel on first success and optionally send a diagnostic? | [Protocol](../contrast_admission/protocol.md), [report](../contrast_admission/report.json), [records](../contrast_admission/runs) |
| G | Does the complete Relay versus Single contrast repeat on every remaining eligible rejection outside the D–F repairs? | [Protocol](../contrast_followup/protocol.md), [report](../contrast_followup/report.json), [records](../contrast_followup/runs) |
| H | Does the policy contrast survive a larger per-call output ceiling under the same total limits? | [Protocol](../contrast_capacity/protocol.md), [report](../contrast_capacity/report.json), [records](../contrast_capacity/runs) |
| I | Does the adaptive strategy help on repeated repairs of Exercism functions? | [Protocol](../contrast_fork/protocol.md), [design and accounting](../contrast_fork/README.md), [report](../contrast_fork/report.json), [records](../contrast_fork/runs) |
| Transfer | What changes on 500 archived SWE-bench Verified issues given idealized verdict access? | [Methods and limitations](../contrast_transfer/README.md) |

D, F, G, H and I use strict delivered outcomes. A run must finish, pass live checks, produce a file passing public and held-out rechecks, and stay within the assigned ceilings. F reuses E's initial public failures, including case exceptions, with fresh repair requests. E and F share tasks. G uses failures from A–C excluded from D, with no overlap in repair IDs with D–F. H samples fresh trajectories on exactly the G states. It is a sensitivity test, with no new problems. I uses separate public exercises, two rounds and six arms with the same per-run ceilings as G. No protocol has an independently timestamped registration. The repository replay uses archived report histograms. It does not evaluate these agents on repositories.

[Trial results and scope](results.md) · [1,200 D–H runs](assignments.csv) · [840 I assignments](../contrast_fork/assignments.csv) · [Selection bound](availability.json) · [Prior work](../../docs/research/contrast-prior-art.md) · [Manuscript preparation](journal.md)

## Replay without a key

Run `python3 -S experiments/contrast/check.py` from the checkout or extracted archive root. The script checks the archive manifest when present and recomputes the tables below. A–C account for 1,278 attempts, 609,939 tokens and USD 0.052019735. These cohorts include 218 task IDs and 436 model assignments, of which 414 were gradable. A, B and C have different primary comparisons.

In the repository root, use Python 3.11+ and the standard library. The following commands never import a submission, run generated code or call a model. Each comparison should print nothing. They work in the offline archive as well.

```sh
set -e
cd experiments/contrast
python3 -S report.py | diff -u report.json -
python3 -S report.py --replication | diff -u replication/report.json -
for table in cascade frontier audit lazy uncertainty; do
    python3 -S "$table.py" | diff -u "$table.json" -
done
python3 -S online_report.py | diff -u prospective/report.json -
for study in contrast_repair contrast_peer contrast_admission contrast_followup contrast_capacity contrast_fork; do
    python3 -S "../$study/report.py" | diff -u "../$study/report.json" -
done
python3 -S availability.py | diff -u availability.json -
python3 -S ../contrast_transfer/replay.py
```

The first two reports check the local plans, selected file hashes, assignments, receipt identity, recorded limits, control status and cohort separation. The grade files supply equality classes and held-out Boolean outcomes. A class number is local to one input and has no ordinal meaning. A null row is ineligible. A label query returns matching indices. The reference row in each grade file is retained for simulation and auditing. A skipped control has no grade receipts.

The prospective audit matches decision hashes to an on-disk seal, checks online versus later calls and compares the online index against fresh grades. These records support local auditability. They cannot authenticate the time of a decision or validate the underlying reference implementation. The protocols were recorded locally without an external registry.

## Reading the repair ledger

[assignments.csv](assignments.csv) has one row per full coding-loop run through H. Rebuild it with `python3 -S experiments/contrast/assignments.py`. Match on `study, problem, endpoint`, then compare arms. G and H share initial states with different per-request limits. Cluster by problem, keeping all its endpoints together. The endpoint codes `m3` and `q9` denote Ministral 3B and Qwen 9B. `public_delivery` requires completion in the live loop. `strict` additionally requires the independent rechecks and all ceilings. `passed_file_seen` can include an unsubmitted candidate. The seed and final hashes use the project's canonical JSON string encoding. A blank final hash means that no final file was captured. `receipt_sha256` hashes the raw corresponding run file. A packed message can be ignored by the receiving model.

[Study I](../contrast_fork/README.md) has a second ledger, keyed by exercise, endpoint, arm and round. The main effect averages differences within exercises before averaging across exercises. The aggregate [availability audit](availability.py) checks that no strict success is counted without a passing archived revision. Its counts describe recorded trajectories, including shared tasks and repeated draws. Keep interrupted slots separate from known absence of passing files.

## What to compare

| Question | Results | Interpretation |
|---|---|---|
| Which single answer should a worker request? | [A](report.json) and [B](replication/report.json) | Maximum separation improved by 2 and 1 hits over the first input. The follow-up criterion failed. |
| Can a controller defer the next worker? | [Static replay](cascade.json) and [scheduler](runtime.json) | 541 of 972 slots produced exactly the same ordered selections. |
| Is the exact decision cheaper in principle? | [Lower bounds](frontier.json) | At least 541 slots and 4,006 distinct labels under unrestricted completions. |
| What if survivors share an error? | [Audit](audit.json) and [uniform baseline](lazy.json) | Splitting until agreement left 51 panel failures and 13 audit failures. Full checking abstained on the 51. |
| How sensitive are the paired differences? | [Task resampling](uncertainty.json) | Model pairs stay together. The ranges condition on the recorded drafts. |
| Does real early stopping agree with later exhaustive evaluation? | [C](prospective/report.json) | 126 online requests, 144 control requests, 90 unchanged decisions. 74 strict hits, 13 abstentions, 3 incorrect deliveries. |

## Full checkout checks

With the project environment installed, these extra commands use the actual recursive scheduler on opaque candidate identifiers and run tests. Invoke from the repository root.

```sh
uv sync
.venv/bin/python -m experiments.contrast.runtime | diff -u experiments/contrast/runtime.json -
.venv/bin/python -m pytest -q tests/test_contrast*.py
```

The runtime adapter tests early exit with a fixed stream. It discards prompts and cannot establish the value of communication. The prospective driver uses the single-model meter and the project's clean-room checker directly. It does not activate a production policy.

The formal artifacts use Lean Std with the toolchain pinned in this directory.

```sh
cd experiments/contrast
for file in Selection.lean Elimination.lean Certificate.lean Order.lean Exposure.lean Delivery.lean; do
    lean -DwarningAsError=true "$file" || exit 1
done
tectonic paper.tex
tectonic supplement.tex
```

Both vector plots are included. To regenerate them run `python3 figure.py` and `python3 effects.py` with ReportLab installed. [Selection](Selection.lean) treats the first strict hit, [Elimination](Elimination.lean) the promise of a full match, [Certificate](Certificate.lean) compatible completions of Boolean panels and [Order](Order.lean) shared label counts. [Exposure](Exposure.lean) proves sharp bounds for a policy that reuses identical requests. [Delivery](Delivery.lean) bounds the improvement from reselecting a final file while holding all proposals fixed and proves bounds on the effect of missing observations. The proofs do not cover the Python interpreter, reference code, API, model behavior or correctness outside a panel.

## Regeneration and boundaries

The following operations need a full checkout. The dataset download uses the network. The graders execute untrusted programs, require a working project sandbox and may produce timing differences. Use an isolated environment, with no credentials available to the programs. `python -m experiments.external_plus.fetch` downloads pinned archives. The manifests list release hashes and the exact assignment. The initial and follow-up graders are `python -m experiments.contrast.score` and `python -m experiments.contrast.replication score`. They report grade drift instead of silently replacing archived outcomes.

**Live collection costs money.** Use a clean, separate destination for a new study. Preserve the frozen plans and records. In A the order of collection was preflight, freeze, controls, live, score. In B it was freeze, controls, live, score. C uses `prospective.py` in the sequence freeze, control, online, suffix, score. Never run these stages in parallel. The suffix is an experimental control, with its own charges. Each request sends a public specification, an entry point and a fixed role through OpenRouter. No private project files are needed. Prices, availability and response content can change. A new generation is a new sample.

The six Lean files contain 35 theorem declarations. Section 9 of the technical supplement gives a separate analytic minimax proof. The test suite verifies its counting identity for every error placement and query set through seven positions.

The original design reservation across A–C was USD 1.962. It was a ceiling for collection, separate from actual metered spend. Recorded usage is in the reports. Fields ending in `usd_e9` use billionths of a dollar. The results are from selected public Python functions and a custom exact-equality grader. They are unsuitable as official benchmark scores or evidence for a universal Swarm advantage.

## Re-executing the repair graders

Offline replay is the default. Running a grader executes untrusted generated code and needs the complete repository, a functioning isolated execution backend, and the pinned inputs. The archive alone is sufficient for reanalysis. For D the external [QuixBugs source](https://codeload.github.com/jkoppel/QuixBugs/zip/4257f44b0ff1181dedaedee6a447e133219fcebf) goes at `data/eval/contrast-quix.zip` with SHA-256 `0926648bc8bb4a027428785c5fbb8e36acae4555e4beec181934859d53298c62`. See [upstream license](../contrast_repair/QuixBugs.LICENSE). The ABC data and public seed snapshots must remain intact.

Run `.venv/bin/python -m experiments.contrast_repair.audit grade`, then the corresponding `contrast_peer.audit grade` and `contrast_admission.audit grade` modules from the project root to check grades against sealed receipts. For G the entry point is `.venv/bin/python -m experiments.contrast_followup.run grade`. For H run `.venv/bin/python -m experiments.contrast_capacity.run grade`. For I see [the material and instructions for independent regrading](../contrast_fork/README.md). The sandboxes can time out on other machines. Preserve differences. The offline checks do not certify the underlying reference answers or prove when a seal was recorded.

For a new trial, use a separate checkout with dedicated output directories. D runs dataset preparation, lock, live, seal, grade and report. E runs cohort preparation, lock, live, seal, grade and report. F requires the E public snapshots and then runs lock, live, seal, grade and report. G first recovers the remaining failures from the frozen banks with its prepare module and uses F’s two unchanged configurations. H takes the same states, doubles only the requested output ceiling and uses a new order. Inspect each module's command-line entry point before new inference. Paid execution requires a fresh budget across phases. The recorded phase limits are independent and cannot be summed into a promise about a new run. An interrupted assignment must never be silently replaced.

## Rebuilding the new results

After checking the two assignment ledgers, these standard-library comparisons should produce no differences.

```sh
python3 -S experiments/contrast_fork/sensitivity.py | diff -u experiments/contrast_fork/sensitivity.json -
python3 -S experiments/contrast/availability.py | diff -u experiments/contrast/availability.json -
python3 -S experiments/contrast/fork_figure.py | diff -u experiments/contrast/fork-figure.tex -
```

The main manuscript includes the generated LaTeX figure. The supplement retains the two earlier PDF figures. See [the recorded interruption](../contrast_fork/README.md#recorded-interruption) for study I. Five interrupted assignments count as unsuccessful in all main comparisons, including both rounds' denominators.
