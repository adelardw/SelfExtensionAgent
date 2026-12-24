# One More Task at Most

A small-model routing experiment, a separate algorithmic control and a Lean 4 replication. Prepared for human analysis. No submission has been made.

[Working paper](paper.pdf) · [Source](paper.tex) · [Protocol](protocol.md) · [Search diagnostic](extension.md) · [Fresh packing study](packing_protocol.md) · [Proof inventory](proofs.json)

## Reproduce from a checkout or unpacked supplement

Use the repository root or the root of the extracted ZIP. Keep the two source modules under `src/coding`. Requirements for offline replay are CPython 3.13 (tested on 3.13.6) and an already installed Lean 4.33.1 toolchain with Std. No mathlib, external Python packages, model weights, API keys or raw conversations are needed. Check `lean --version` from the experiment folder first. Elan can fetch missing toolchains, so install the pinned version ahead of time if working offline.

```sh
cd experiments/certified_portfolio
python3 -B -S audit.py
```

The audit regenerates 567 prompt digests, the development choice, all paired outcomes, the numeric reports and the literal Lean inputs. It concatenates the four modules into one temporary compilation unit, kernel-checks 35 declarations with warnings treated as errors, checks the axiom inventory and requires four intentionally false statements to fail for the right reason. Run `python3 -B -S study.py --check`, `python3 -B -S search.py --check` and `python3 -B -S packing.py --check` for Python-only reproduction. To open the generated Lean module directly make `Witness.olean` and `Replay.olean` available on LEAN_PATH, or use these commands in a disposable copy.

```sh
lean -DwarningAsError=true Portfolio.lean
lean -DwarningAsError=true -o Witness.olean Witness.lean
lean -DwarningAsError=true -o Replay.olean Replay.lean
LEAN_PATH=. lean -DwarningAsError=true Frozen.lean
```

From the ZIP root run `shasum -a 256 -c SHA256SUMS`. Checksums check internal consistency. They do not authenticate the data, certify experimental timing or establish the provenance of a hosted response. All protocols were recorded locally. The primary protocol preceded development measurements. The search extension followed development selection and preceded test collection. The 120-task packing follow-up was designed after observing the original test failures. Weights and prompt parameters remained fixed throughout cloud collection.

## Results and interpretation

| Procedure | Solved | Unit and ceiling | Report |
|---|---:|---|---|
| Qwen3.5-9B root | 9/72 | 1 generation | [results](results.json) |
| Repeat control | 12/72 | 3 generations | [results](results.json) |
| Evolved order | 12/72 | 3 generations | [choice](choice.json) |
| Any passing proposal in the entire pool | 13/72 | post-hoc ceiling | [kernel census](Frozen.lean) |
| Input-order DFS | 59/72 | 128 prefix probes, zero calls | [search](search_results.json) |
| Model-guided DFS | 56/72 | 128 probes and one call | [search](search_results.json) |
| Alternating DFS | 52/72 | 128 probes and one call | [search](search_results.json) |
| Original order, new packing inputs | 33/120 | 128 probes, zero calls | [packing](packing_results.json) |
| Descending order, same inputs | 105/120 | 128 probes, zero calls | [packing](packing_results.json) |
| Descending plus symmetry | 106/120 | 128 probes, zero calls | [packing](packing_results.json) |

Do not treat probe counts as tokens, or the packing solver as a gain in model quality. Input-order DFS solved 24/24 independent set and 24/24 exact cover tasks. Every direct model win came from independent set. The one available additional direct solve is `independent-23`. Descriptively, repeat1 followed by construct covers all 13 hits. This schedule was identified after test and has no out-of-sample estimate.

Selection evaluated 114 of 400 possible assignments. Exhaustive scoring confirmed the same development optimum. Only one of 144 development proposals passed, so the policy has little basis for generalization. The primary tie is structural. Both policies visit the same candidate set. The conditional p-value and zero resampling width are degenerate and cannot support an equivalence claim. On the follow-up, joint versus input wins 77, loses 4 and ties 39. The regressions are fresh-018, fresh-066, fresh-082 and fresh-103. Every run had a finite budget. A miss does not establish infeasibility.

## The proof boundary

* [Portfolio.lean](Portfolio.lean) gives universal statements about an abstract first-success scheduler, coverage under permutations, a fixed-pool ceiling, a two-stream reserve, conditional format preservation and evidence freshness. The input to the cache theorem is an already admitted suffix. It assumes every passing answer has the requested format. Freshness uses equality of abstract scope and candidate IDs. It says nothing about cryptographic collision resistance. The incumbent bound needs the previous elite to be retained. The five-player result enumerates all orders for the finite coverage game. Credit is for a role in this pool, independent of pricing.
* [Witness.lean](Witness.lean) defines finite predicates independent of the Python checker. Inputs are natural numbers after parsing. Assignments have exactly one bin per weight. Vertex and set indices must be distinct and in range. For exact cover, the flattened selected sets must be a permutation of the universe. The accepted-witness theorem applies only to these finite predicates.
* [Replay.lean](Replay.lean) uses a stack, stable insertion sort and deduplication by residual capacity for identical bins. [Frozen.lean](Frozen.lean) checks all 423 parsed test proposals and accepted search witnesses. It recomputes 576 capped packing outcomes including abstentions. General sorting and symmetry lemmas concern feasibility with an unrestricted search. They do not imply monotone success at finite budget. Lean does not replay the DFS for the two other families, prove the Python implementation, validate billing or certify general language-model performance.
* [certify.py](certify.py) requires a clean proof dependency inventory. The only allowed dependencies are propext, Classical.choice and Quot.sound. The finite theorems use kernel reduction. Original inputs, generator correctness, the verifier specification and the bridge from observations to literal inputs remain part of the trust boundary.

## Data and live replication

`dev.jsonl` and `test.jsonl` contain only synthetic task IDs, roles, bounded integer arrays, request digests, status, truncation flag, elapsed milliseconds and usage. `tasks.py` reconstructs the problems. Each recorded proposal is charged once during acquisition. Replayed policies select subsets of the observations, so their costs must not be added together. The test recorded 423 calls, 66,702 tokens and USD 0.005798506. Development recorded 144 calls, 22,340 tokens and USD 0.001933752. A separate transport pilot cost USD 0.000006332. No key, hidden reasoning, account label, original source, personal data or private discussion was submitted as model input.

Acquisition is optional. Only `collect.py` accesses the network. It requires httpx, python-dotenv and an OpenRouter key in `OPEN_ROUTER_API_KEY`. The provider and rates may change. The collector requests a hard maximum unit price and stops before a batch whose estimated total would exceed USD 0.08 per stage. The local reservation is an estimate. Use a provider-side spending cap if needed. Fresh responses are a new dataset. Use new paths, keep them separate from the frozen files and preserve failed observations.

```sh
python3 collect.py dev --live --out new-dev.jsonl
python3 collect.py test --live --out new-test.jsonl
```

This graph is a replay of isolated generation calls through a bounded scheduler. The regular interactive harness is not measured end to end. In the full checkout the optional math operation uses the same packing search and rechecks the assignment in original order. It never automatically promotes the evolved policy.

## Paper and packaging

The PDF is a working document prepared with AI, unsuitable for direct submission under the workshop policy. For local typesetting copy the [ICLR 2027 style](https://github.com/ICLR/Master-Template/blob/master/iclr2027/iclr2027_conference.sty) and `paper.tex` to a clean directory, then run `tectonic --untrusted paper.tex`. The draft uses Times New Roman with XeTeX, with a standard Times fallback for pdfLaTeX. The supplied PDF used Tectonic and the style with SHA-256 `797deef41724e93761426ac0cbcca46279a91cc650dd1f0ce76a4f08d2098ea6`. The header marks its actual status.

In the complete checkout `python3 -B -S package.py --check` verifies the supplement against the current files. Only an explicit allowlist enters the ZIP. A release must have an independent privacy, licensing, authorship and citation review.
