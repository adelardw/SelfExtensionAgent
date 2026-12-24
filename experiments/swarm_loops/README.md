# What Should a Swarm Remember?

This packet studies how much of a failed draft the next worker should inherit. It includes a controlled comparison of five controllers under the same per-task model and public check ceilings. One physical sample was shared for identical initial role requests. No aggregate rank is used as the optimization target.

## Offline audit

From the repository root or the extracted archive root, use Python 3.11–3.13 without third-party packages. Commands below only parse data and code strings. They never execute generated code or call a model.

```sh
python3 -S experiments/swarm_loops/analyze.py
python3 -S experiments/swarm_loops/verify.py
lean experiments/swarm_loops/Routing.lean
```

Lean 4.33.1 with Std checked eleven statements. The proof file prints axioms for each. The finite counting argument in Section 3 and the experimental claims are separate from those proofs.

For the extracted archive, check SHA256SUMS at the archive root with `shasum -a 256 -c SHA256SUMS`. These local digests check consistency. They provide no independent timestamp or guarantee that a provider delivered the saved text.

## Navigation

- `manifest.json`, `protocol.md`, `run.py`, `tasks.py`, `private.py` and the referenced files define the primary study. The central prompt builder is `messages` in `run.py`.
- `calls/` contains 134 response records with request hashes, source, errors and usage. Content is untrusted. Do not execute it outside the sandbox.
- `selection/` contains 75 traces with branch IDs, budgets, candidate origins and public events. `selections.json` binds them. `scores.json` holds post-selection labels. `report.json` is reconstructed by `analyze.py`.
- `census/` contains 1,110 task–source grades computed after selection. The enumeration includes hypothetical mixtures of serial proposals. The Solo column counts only original whole files. `verify.py` checks the partition, the cache response matrix and the fixed-bank replay counts.
- `replay.json` contains 45 pairs of post hoc observer traces. Each receives the final bank upfront, with a fresh allowance. This measures search conditional on the proposals.
- `stress.py` and `stress.json` document the post hoc initially oversized cache probe. All four passing mixtures fail the extension. These labels never enter the primary score.
- `src/harness/loops.py` implements the opt-in controller. `src/harness/pruned.py` contains the later observer. Both need an isolated verifier, per-request model limits and a stable task epoch supplied by the caller. The normal CLI is unchanged.

## Full repository only

The archive provides the analysis, study sources and relevant implementation excerpts. Full sandboxed execution additionally requires the original application, its dependencies, the reviewed integrity baseline and the OS sandbox. The following modules consume existing proposals without model calls. They compare recomputed files to the frozen artifacts. Use Python 3.13.6 in the project environment.

```sh
python -m experiments.swarm_loops.recheck
python -m experiments.swarm_loops.census
python -m experiments.swarm_loops.replay
python -m experiments.swarm_loops.stress
python -m pytest -q tests/test_harness_loops.py
```

The original driver locks the complete integrity tree. The later observer was added after the primary lock. The recheck entry point verifies current integrity and requires exact equality with the old tree after excluding that single addition. It compares all other settings and files. Later changes to the locked source must use a separate study snapshot.

## Typesetting

From `experiments/swarm_loops` run `tectonic swarm.tex`. Both figure PDFs are included. To regenerate them run `python figures.py` with ReportLab. The tables are checked against the offline report. The main manuscript and the earlier verifier audit concern different protocols and must be analyzed separately.
