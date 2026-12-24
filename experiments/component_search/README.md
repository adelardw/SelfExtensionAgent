# When Should a Swarm Stop Recombining?

[Working paper](paper.pdf) · [LaTeX source](paper.tex) · [Formal model](Reuse.lean) · [Architecture decision](../../docs/adr/0005-component-search.md)

This study asks when the controller should spend another test, retain a dependency or request a new implementation. The unit of inference is a task. A sample is a separately prompted draft. A combination is a candidate built from a frozen pool. The three quantities have different denominators.

## Main comparison

Nine small single-file Python tasks cover software utilities, ML metrics and mathematical algorithms. The model was Qwen3.5 9B via OpenRouter. The common pool contains 36 attempted generations, 34 nonempty outputs, a rate limit and an output-token exhaustion. The pool used 32,505 reported tokens at USD 0.00368647. Four proposals per task were requested before selection. Generation used the harness model wrapper and Draft schema. The comparison replays public selection on those proposals. It does not evaluate three independent end-to-end harnesses.

| Strategy | Public suites charged | Public passes | Held-out passes | Recovered beyond originals |
|---|---:|---:|---:|---:|
| Whole drafts | 31 | 2 | 1 | 0 |
| Single function | 78 | 3 | 2 | 1 |
| Dependency groups | 79 | 3 | 2 | 1 |

All three accepted the first publicly passing routing draft, which failed held-out tests. The crossover policies recovered rational arithmetic. The same cap of 12 public checks per task applies to all policies. Whole drafts naturally terminate early. The adaptive replay uses the production crossover routine with at most the remaining public-call allowance. Interactive search has a smaller splice budget and can request repairs, so replay scores are specific to this protocol. The tasks and protocol were hashed locally before generation. Evaluators and analysis were developed during the study. No independent registration or blinding of the study designer is claimed.

## Diagnostics and limits

* [Source census](ceiling.json) includes 775 distinct texts within fixed helper layouts. The count includes whitespace and ordering variants. Three tasks have at least one held-out success. Six have no public solution in this restricted enumeration. Search order by itself cannot fix those six pools.
* [Projected replay](projected.json) takes only complete three-function layouts without module imports. A test-to-function mapping is supplied. Synthetic imports encode references discovered by the adapter. The engine reconstructs the exact local scope, then the adapter removes artificial imports and checks the corresponding unmodified bodies. This gives 375 vectors after deduplication. Rejections eliminate 245 of them in 57 local queries. Three terminal calls yield two held-out passes. The cap of 256 and the unit of a local query differ from the main comparison.
* [Regeneration](contract-scores.json) uses the same six exhausted pools and a single additional request per strategy per case. Complete-file and single-function attempts with old code both passed zero. Seven of the twelve assembled programs had the original AST. A later intervention replaced source with function signatures and passed one task. Four of its six replies failed the one-function insertion contract. This intervention was designed after observing failures. Results are exploratory.
* [Closed-loop replay](loop-scores.json) uses the same signature-only replies through the production refine API. For F-measure, four rejected implementations of counts ruled out 64 assemblies. The graph requested counts, retained fbeta and aggregate and ran all local and terminal checks again. Total declared cost was nine units. The accepted program passed held-out checks. Four cases abstained and one exhausted its replacement. This replays the preceding intervention and adds no independent samples.
* [Factorial test](controlled.json) covers four dependency layouts, 16 planted targets and four price rotations per layout. At budget 18 the adaptive policy solved 143 of 256 versus 144 for both DFS baselines. At budgets 24, 36 and 208 all solved 256. In 16 impossible worlds with a generous cap, total cost was 1,568 for both memoizing methods versus 1,968 for plain DFS. This is a caching effect. These cells share programs and are not independent benchmark samples.
* [Archive replay](archive-scores.json) uses older interval-scheduling sources from three earlier series. This checks multi-file integration on existing drafts. The flat pool was incomplete. Archive coverage differs across methods.

All new generations together used 55,408 reported tokens at USD 0.00582988, including 18 exploratory follow-ups. This excludes historical archives, sandbox CPU, development and paper preparation. Model API logs contain no private prompts or machine paths. The evaluation uses project validation and a temporary sandbox per invocation. Public and held-out examples are fallible. Time limits, malformed replies and program errors count as failed submissions in these experiments. In production, environmental failures must be distinguished from conclusive logical failures.

## Using the graph

The opt-in interactive path uses adaptive swarm search and existing registered checks. Single-module replacements, preview allocation and partial-result repair are integrated in CodingHarness. The multi-file search is a programmatic API. No background provider call is started automatically. [loop.py](loop.py) is an executable adapter with recorded replies. [archive.py](archive.py) verifies real Python files as separate modules.

```python
from src.coding.obligations import digest
from src.coding.swarm_graph import SwarmGraph

def option(path, source, risk=0):
    files = {path: source}
    return risk, digest(files), files

async def run(workspace, pool, verify, propose):
    graph = SwarmGraph(workspace, {}, set(pool))
    report = {}
    winner = await graph.refine(
        pool, verify, propose, limit=32, rounds=1,
        costs={None: 3}, refresh_costs={k: 2 for k in pool}, report=report,
    )
    return winner, report
```

Each key in the pool is a required registered check with a list of options for a single flat Python module. Supply all mandatory checks. Use compose instead of refine for verification only. Provide an async verifier receiving a check label and a new dictionary of files. A label of None requires the complete integration suite. A local call must be deterministic and isolated on precisely its inputs and an immutable base. Return a Boolean for a conclusive outcome. Abort or return None for an unavailable check. Never execute untrusted code directly in the host process. The host owns the sandbox, resource limits and authorization.

The async proposal callback receives requested slots and retained digest IDs. Return exactly one fresh option for each requested slot, or None to abstain. A new epoch tests the proposed replacements with the retained witness. The solver rejects duplicates, path changes and mismatched hashes. It never writes the workspace, marks real checks as passed or grants tool access. No cached local pass carries into a fresh epoch. Prices are declared positive integers, not automatic dollar estimates. A price table, version pool and verifier must be constant during each solve.

## Reproducing without paid calls

Run from the repository root in an environment with the project's Python 3.13 dependencies, valid integrity inventory, supported system sandbox and Lean 4.33.1. The audit checks committed data and hashes without importing generated code. The evaluator scripts compare regenerated artifacts to existing results and refuse mismatches. Output paths under the study folder are relative to the script. Existing verified outputs do not require provider credentials.

```sh
.venv/bin/python -m experiments.component_search.audit
.venv/bin/python -m experiments.component_search.controlled
.venv/bin/python -m experiments.component_search.evaluate
.venv/bin/python -m experiments.component_search.evaluate --score
.venv/bin/python -m experiments.component_search.diagnose
.venv/bin/python -m experiments.component_search.projected
.venv/bin/python -m experiments.component_search.archive
.venv/bin/python -m experiments.component_search.refresh
.venv/bin/python -m experiments.component_search.contract
.venv/bin/python -m experiments.component_search.loop
.venv/bin/python -m pytest -q tests/test_component_search.py tests/test_swarm_graph.py tests/test_swarm_search.py
cd experiments/component_search
lean -DwarningAsError=true Reuse.lean
tectonic --only-cached paper.tex
```

The paper build uses a populated Tectonic cache. The protocol, controlled, refresh and contract hash files record study stages. The artifact manifest is a post-run checksum, not a timestamp authority. The additional generation entry points require network access. The original paced recovery script is a live generator and is excluded from the replay commands above.

Lean checks pruning, a weighted cost bound given a unique trace, a conditional matching lower bound, a terminal-flip witness and a repair lower bound for a finite projected catalog. The bitset algorithm is tested against brute-force subsets on 60 constructed conflict families. AST extraction, isolation, freshness of inputs, sufficiency of tests and correctness of the Python implementation remain engineering obligations. No claim is made for general theorem proving, large repositories or universal superiority.
