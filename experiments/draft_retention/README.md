# When a passing draft never reaches the user

[Working paper](paper.pdf) · [LaTeX source](paper.tex) · [Standalone replication archive](replay.zip) · [Data dictionary](REPRODUCE.md) · [Publication checklist and critique](SUBMISSION.md)

This is a development study of a tool-using harness. Out of 68 logged runs, 48 contain at least one proposal passing a finite checker and 27 end in verified delivery under the recorded task rubric. The other 21 consist of 17 pauses, three errors and one failing completion. Four runs overall report completion despite failing the rubric. These counts come from a changing harness and a small set of repeated tasks.

A last-three policy already retains a passing proposal in 47 of 48 runs with a hit. Protecting a format match changes one error run and ties two simple baselines. This result motivated a more specific intervention. When active verification stops, an unchanged eligible answer can go through fresh checks on explicit resume. Of the 14 historical verification pauses, only 11 final proposals pass the finite checker. Automatic acceptance would be unsound. A format match does not imply correctness.

## Run the offline analysis

From the checkout root, with Python 3.11+ and no external dependencies, run

```sh
python3 -B -S experiments/draft_retention/replay.py --check
python3 -B -S experiments/draft_retention/package.py --check
```

The first command verifies the data digest, independently grades the finite fields, checks the paired observations, evaluates five policies on identical streams, recomputes clustered sensitivity and enumerates 9,840 small streams. The second verifies an explicit list of files against the frozen supplement. In a clean copy without an existing ZIP, omit `--check` from the second command to build it. The standalone ZIP contains the two analysis scripts, the projection, both reports, instructions and checksums. Its SHA-256 is `819f7947e44b201bd0f73311ebbdf7fc01eb2435570cd350930e6455698154ba`.

## Run the intervention in the full checkout

Use the project's Python environment and a working OS sandbox. The following commands need no API keys or model server. Run in an offline checkout without credentials.

```sh
python -B experiments/draft_retention/interruptions.py --check
python -B -m pytest -q tests/test_draft_retention.py
```

Every distinct pair of problem and projected answer with all required text fields present enters once. We remove prose, script the actor, use a fixed verification program for each family and script approval after a passing probe. Each arm gets a fresh workspace and a two-call review budget. Contract extraction uses one call, leaving insufficient room for both probe design and review. Resume reuses the contract. Control removes only the pending review reference. A single resumed step isolates the first decision. The trial asserts a new bound executable verdict and exact status. It records actual dispatch counts and outcomes for each arm.

| Observed on resume across 31 pairs | Regenerate | Retry |
|---|---:|---:|
| Actor dispatches | 31 | 0 |
| Probe plans | 31 | 31 |
| Reviews | 18 | 18 |
| Delivered | 18 | 18 |
| Paused | 13 | 13 |

These dispatch counts follow from scripted behavior. The intervention has not been tested with live inference. A live actor could improve a bad answer or damage a good one. The experiment does not estimate token savings. It does not recover the 21 historical losses.

## Data provenance and boundaries

The optional conversion below requires the original private, frozen report tree and a new output path. Never point it at untrusted archives. It is unnecessary for replication from the provided projection.

```sh
python -B experiments/draft_retention/extract.py data/eval /path/to/new-projection.json
```

The converter includes all top-level `parameterized_quality_ladder_not_public_benchmark` reports. It rejects unexpected task changes, workspace revisions, steering, duplicate workspaces or inconsistent grades. It discards software tasks before reading their logs. It assigns local problem, model, report and build labels, extracts bounded values and drops free text. Treat newly collected reports as a new dataset. Never modify frozen artifacts to force a check to pass. The original telemetry remains private. [REPRODUCE.md](REPRODUCE.md) describes the assumptions that cannot be checked in the public projection.

## Build the paper

Place [the ICLR 2027 style](https://github.com/ICLR/Master-Template/blob/master/iclr2027/iclr2027_conference.sty) next to a copy of `paper.tex` in an empty build folder. The style used here has SHA-256 `797deef41724e93761426ac0cbcca46279a91cc650dd1f0ce76a4f08d2098ea6`. Run `tectonic --untrusted paper.tex` there. TeX may download standard packages on the first build. A full local cache also supports `--only-cached`. The draft adjusts the header to report its actual status. The workshop template and disclosure must be checked before any submission.

The draft and analysis were prepared with substantial AI assistance. This material is for human review and independent writing. It has not been submitted.
