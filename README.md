# Self-Extension Agent

**Swarm lets one language model work alone or organize a team under a shared
budget.** The agent starts alone. It can ask one worker for help or create
nested groups that exchange findings, propose changes and check the result.
One inference slot is enough to run all roles in sequence. No training or
separate orchestration model is required.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Recorded runs](#two-recorded-runs) · [Implementation status](#implementation-status) · [Experiments](#experiments) · [Offline replay](#offline-replay)

Use `sea code` or `sea solve` for Swarm. Both run the same [task loop](src/coding/harness.py)
for software changes, algorithm experiments, calculations and Lean checks.
Plain `sea` opens the separate [LangGraph assistant](#other-entry-points).

**Research.** [Choosing and Repairing Code Under a Fixed Budget](experiments/contrast/paper.pdf)
compares repair strategies on two small models. You can [replay the results](#offline-replay)
without an API key.

## Quickstart

Use Python 3.13 or later and [uv](https://docs.astral.sh/uv/). From a trusted
checkout, install the development and JavaScript tool dependencies, then list
the workflows without calling a model.

```sh
uv sync --frozen --group dev --group project-tools
.venv/bin/sea workflows
.venv/bin/sea code --help
```

**Cloud.** The [checked-in configuration](config.yml) selects
`google/gemini-3.1-flash-lite` on OpenRouter. Use `sea key` for a hidden prompt
or set `OPEN_ROUTER_API_KEY` in your environment. The planning command below
calls the model and can send selected source excerpts to the provider.

```sh
.venv/bin/sea key
.venv/bin/sea code --root . --plan "Trace how a rejected edit reaches a repair worker"
```

**Local.** With an existing loopback llama.cpp server and a loaded model named
`sea-local`, use the following command. The local adapters require a reported
parameter count of at most 10B. Ollama is also supported through
`--backend ollama --model MODEL_NAME`.

```sh
.venv/bin/sea solve --backend llama_cpp --base-url http://127.0.0.1:8081/v1 \
  --model sea-local --same-model --plan "Map the checks in this repository"
```

**Work on a project.** Replace `./project` with a trusted Python checkout that
has `pyproject.toml`, a `tests/` directory and a working pytest environment.
`--auto` authorizes project edits and commands. Use `--plan` for inspection or
omit both flags for interactive approval.

```sh
.venv/bin/sea code --root ./project --auto --require-check pytest \
  "Reproduce the failing test, fix the cause and add a regression test"
```

In `sea code -i`, send another message while work is running. For example,
“Keep the public API unchanged” updates the request, while “What is blocking
the tests?” asks for status. The router can ask for clarification when the
target is ambiguous. Use `/agents`, `/context`, `/workflows` and `/budget` to
inspect a run. Use `/pause` and `/resume` to interrupt and continue it.

## Architecture

The [owner](src/coding/harness.py) runs the task loop. On each turn the model
can plan, call a tool, delegate or finish. The runtime validates the action
against the current permissions, remaining budget and outstanding work.

```mermaid
flowchart TD
    U["Task"] --> O["Owner and shared budget"]
    F["Chat follow-up"] --> R["Thread router"]
    R --> O
    O -->|Work directly| T["Tool or draft"]
    O -->|Delegate| W["Worker or nested group"]
    W -->|Return evidence or patch| O
    T --> V["Check current revision"]
    V -->|Failure on a supported edit| S["Repair search"]
    S -->|Propose a revision| V
    V -->|Report outcome| O
    O -->|Finish| D["Delivery decision"]
    D --> M["Separate reuse decision"]
```

The [general scheduler](src/coding/minds.py) manages agents and their
workspaces. For an eligible edit with a registered check, the owner can also
invoke [recursive repair search](src/coding/swarm_search.py). That search
compares candidate revisions using the check. It shares the owner's limits.
An ordinary question can finish without ever entering repair search.

| Structure | What it controls | Implementation |
|---|---|---|
| Delegation tree | Who owns the task, who can create children, and who integrates their work | [Scheduler](src/coding/minds.py) · [Orchestration](src/coding/orchestration.py) |
| Communication graph | Which findings can move across branches, including between subtrees, and what fits in the next request | [Exchange](src/coding/swarm.py) · [Notes](src/coding/channels.py) · [Packing](src/coding/packing.py) |
| Dependency graph | Which artifacts and checks support a result, and which records become stale after an edit | [Dependencies](src/coding/swarm_graph.py) · [Runtime](src/coding/swarm_runtime.py) |

A worker has one parent. It can receive information from other branches without
changing that ownership. A **subswarm** is a group led by a worker that delegates
part of its task. Several groups can run concurrently. Each parent waits for
its current group before integrating the results.

### How a task runs

1. **Start alone.** The owner inspects the workspace and records the goal,
   constraints and required checks. The [allocator](src/coding/allocation.py)
   uses observed failures, independent work, prior outcomes when available and
   the cost of another worker to limit delegation. It reserves resources for
   the owner to finish.
2. **Choose a profile and effort separately.** An agent can switch among
   inspection, planning, reasoning, research, implementation, repair, review
   and verification. A [profile](src/coding/profiles.py) changes instructions
   and available tools while preserving working memory. The [effort policy](src/coding/effort.py)
   selects low, medium or high when the provider supports it.
3. **Delegate selectively.** Each worker gets its own history and a scoped
   packet of evidence. A writable worker edits a [private snapshot](src/coding/branches.py).
   A child can delegate again, return a patch, or send an unresolved question
   to its parent or the root.
4. **Exchange evidence.** A worker can keep a note private, target one actor,
   or address a visible subtree. Authors can revise or withdraw versioned
   notes. [Context selection](src/coding/coordination.py) supports `isolated`,
   `shared` and `auto`. An isolated child skips the parent's working history and
   cannot publish shared notes. Automatic exchange selects up to two relevant
   findings for the next turn. A finding may be dropped during packing.
5. **Integrate and check.** The parent reviews proposed changes, handles
   conflicting edits and checks the resulting revision. A failing check can
   trigger a smaller repair, a reconstruction or a request for new evidence.
   The [observer](src/coding/orchestration.py) watches for repeated actions and
   stalls. It can intervene within the same resource and permission limits.
6. **Decide what survives.** The [acceptance policy](src/harness/acceptance.py)
   separates completion, independent confirmation and eligibility for reuse.
   A public test can pass while a withheld test still fails. A stored failure
   can guide a retry, but a change to the underlying files can invalidate it.

### Two recorded runs

The diagram shows the worker relationships in [MBPP+ 773, study H](experiments/contrast_capacity/runs/Mbpp_773-m3-relay.json).
The run used one Ministral 3B slot. Solid arrows show delegation. The dotted
arrow shows a diagnostic included in another worker's request.

```mermaid
flowchart TD
    O["Owner"] --> A["Worker 1 - Repair"]
    O --> B["Worker 2 - Reason"]
    A --> C["Worker 3 - Repair"]
    A -.->|166 bytes of evidence| B
```

The owner initially passed 10 of 16 public cases. Worker 1 reached 12 in a
preview. Its child reached 10. The owner's next two live revisions passed 14
and then 16. The final submission also passed the withheld checks. The log
shows delivery of the message, but cannot establish which step caused the fix.

In [MBPP+ 440, study G](experiments/contrast_followup/runs/Mbpp_440-m3-relay.json),
a sibling received a diagnostic and delegated again. Its preview passed 7 of
15 cases, up from 1. When execution paused, the owner's file still passed
only 1 case. Both policies scored zero. A useful intermediate
candidate can be lost before integration.

Both examples use the experimental [Relay policy](#experiments). Of the
[277 Relay runs](experiments/contrast/assignments.csv), 15 reached depth two.
In 13 of those, a sibling diagnostic also reached a request. Only one of the
13 passed all delivery checks. This subset cannot tell us whether deeper
delegation helped, since harder failures can trigger more delegation.

## Implementation status

The [design record](docs/adr/0007-foundational-swarm.md) defines the research
goals. The [interactive defaults](src/coding/workflows.py) determine which
mechanisms a normal run can use. A feature being available does not mean the
scheduler invoked it on a particular task.

| Mechanism | What runs today | Boundary |
|---|---|---|
| One model, variable team size | Solo execution, one helper or recursive groups under one budget | The scheduler uses heuristics and measured costs. The best group size is unknown. |
| [Worker lifetime](experiments/worker_lifecycle/README.md) | Reuse a report, ask a completed read-only worker up to three follow-ups, trim its context or release it. Workers can discard private session tools. | Follow-ups require current sources and budget. Independent checks need fresh branches. Release preserves the audit trail. |
| [Optional workers](experiments/potential_workers/README.md) | Keep up to 1,000 read-only questions across checkpoints, rank them before dispatch and run one affordable inspection. Archive, narrow or forget prior reads independently. | A one-slot replay ties FIFO with early stopping. On two Python snapshots, first-file hits rise from 167 to 176 out of 518 against BM25. The optional [decision models](experiments/swarm_topology/README.md) tied local ranking on 48 near-ties. |
| Per-agent reasoning and harnesses | Profile switches, bounded custom instructions, separate effort and tool selection | Different group and worker harnesses require a [reviewed catalogue](src/coding/node_harness.py) via `--node-harnesses`. A switch cannot grant new permissions. |
| Horizontal and vertical loops | Peer findings, cross-branch subscriptions, parent handoffs, returns to the root and branch continuation | The [edge policy](src/harness/edge_lattice.py) chooses diagnostic channels. With [`--swarm-topology`](experiments/swarm_topology/README.md), a parent can request a single public report or transfer a completed read-only subtree. The [Lean proof](experiments/swarm_topology/Topology.lean) covers the graph invariants. Active writers cannot migrate. |
| Human intervention and routing | [Thread chat](src/coding/thread_chat.py) and the [semantic router](src/coding/semantic_router.py) handle questions, corrections, branch targeting and queued requests | The optional [task router](src/coding/task_router.py) serves a local JSONL queue with separate project sessions. It runs while its process is active. |
| Memory and recovery | Working notes, cached tool results, [negative memory](src/coding/progress.py) for failed attempts, revision checks and checkpoints | Project-level adaptation requires explicit settings. Transfer across unrelated projects remains unvalidated. |
| Knowledge and tools | Local search and worker-created JavaScript functions tested on examples | [Project tools](src/coding/project_tools.py) require QuickJS and process isolation. Public documentation lookup for repair workers is opt-in via `--swarm-research web` or `--swarm-research mcp`. |
| Composition and verification | Checked patch adoption, registered commands, Lean checks and selected Python counterexamples | Independent references require a supported contract. Agent-written checks can repeat the implementation's mistake. |
| Evolution and credit | [Local strategy search](src/harness/coevolution.py) and [two-worker Shapley values](src/harness/recursive.py) for measured combinations of edits | Credit applies to a particular check and revision. Sustained recursive self-improvement across projects remains unproven. |
| Observation and evaluation | [Live supervision](src/coding/supervisor.py), [event logs](src/agent_train/trajectory.py), replay and selected Lean proofs | Logs describe actions and outcomes. The proofs cover specific rules under stated assumptions. |

### What evolves

For a supported repair, the controller can compare combinations of seven
choices. It varies the preference for a worker pair, reasoning strategy,
context size, recalled evidence, check order, repair versus reconstruction,
and output allowance. That gives **128 possible plans** before feasibility
checks. The controller can keep successful plans, flip one choice and
recombine plans within a repair. Required checks and permissions stay fixed.

This search changes the next request or action. It leaves model weights
unchanged. [Project adaptation](src/harness/continual.py) can retain format
statistics for a model and protocol. The separate [`sea evolve` experiment](src/coding/evolution.py)
evaluates a context-packing patch in isolation and saves a proposal for review.

The [communication policy](src/harness/edge_lattice.py) has a narrower search
space. It can allow a peer diagnostic, a parent diagnostic, both or neither for
an edit. These four possibilities form a lattice under set inclusion. The
system has no single controller that evolves arbitrary networks of subgroups,
tools and verifiers across projects. Performance at thousands of agents is
untested.

## Configuration and safety

The values below come from the `coding` section of [config.yml](config.yml).
They describe normal interactive runs. Research protocols set their own limits.

| Setting | Default |
|---|---|
| Inference | OpenRouter, JSON actions, automatic reasoning effort, separate critic off |
| Team | 12 nodes including the owner, depth 3 below the owner, up to 4 siblings per wave |
| Inference slots for workers | 4 cloud slots or 1 local slot across the tree |
| Budget | 120,000 total tokens, 64 model calls, USD 0.10 worker spending limit |
| Integration | Up to 20,000 tokens reserved for the owner, capped at one third of the token limit |
| Context | Adaptive packing with an 8,000-byte target for actor state, excluding system instructions and schema |

- **Long tasks.** Resume from the same directory and session with
  `.venv/bin/sea code --root ./project --resume`. The default interactive session
  retains its spent budget. Set `--budget-scope project` on each run to share
  limits across tasks in one workspace. [Budget accounting](src/coding/budget_store.py)
- **Checks.** Repeat `--require-check` to require multiple commands. For a local
  Lean project, `--require-check 'lean:Proof.lean#Bounds.safe'` checks the named
  declaration and its axiom dependencies with an installed toolchain.
  [Lean checker](src/coding/lean.py) · [External Python acceptance contract](experiments/acceptance_kernel/README.md)
- **Isolation.** Command execution requires a supported sandbox, such as
  `sandbox-exec` on macOS or `bwrap` on Linux. Keep secrets outside the workspace.
  Inspect project commands before authorizing them. Treat logs, checkpoints
  and generated programs as sensitive. [Security guide](docs/security.md)
- **Troubleshooting.** Run `.venv/bin/sea doctor --offline` for local diagnostics.
  Review the [configuration guide](docs/local_coding_harness.md) for additional
  flags, provider limits and recovery behavior.

## Experiments

[Manuscript (PDF)](experiments/contrast/paper.pdf) · [Supplement](experiments/contrast/supplement.pdf) · [LaTeX](experiments/contrast/paper.tex) · [Protocols](experiments/contrast/README.md) · [Analysis](experiments/contrast/results.md) · [D–H runs](experiments/contrast/assignments.csv) · [I runs](experiments/contrast_fork/assignments.csv)

**Choosing and Repairing Code Under a Fixed Budget** studies how
to select a draft and when to spend more on repairs. Can a pair of repair
workers improve the submitted program under the same spending and time limits?

**Follow-up tests of worker selection.** On 49 other Exercism tasks across
two endpoints, fixed workers with early stopping passed **43/98** independent
checks, adaptive roles **42/98**, and owner retries **39/98**. The two teams
each used 204 calls including the common drafts. A separate experiment improved
the number of drafts passing public tests from 53 to 66. Both policies delivered
43 independently verified solutions. We keep role selection optional.

[Execution feedback](experiments/contrast_feedback/README.md) ·
[Restoring a worker](experiments/contrast_return/README.md) ·
[Sandbox instructions](experiments/contrast_contract/README.md) ·
[Localized edit reconstruction](experiments/contrast_line/README.md) ·
[Manuscript files](output/pdf/swarm-journal-manuscript.zip)

**Earlier six-arm comparison on Exercism.** From 70 executable failures on 50
exercises, each policy ran twice on the same starting programs. With equal
limits, adaptive Swarm delivered **31/140 strict repairs** and the owner
alone **19/140**. The preselected exercise-weighted difference was **+10.5
percentage points** (95% bootstrap interval +3 to +19, exact p = 0.0156).
Both endpoints and rounds showed positive differences. Swarm used 21.6%
more recorded tokens. Three simpler worker configurations each delivered 33
repairs. The individual benefits of nesting, diagnostics and adaptation remain
uncertain. Five interrupted assignments count as failures.
[Study I and limitations](experiments/contrast_fork/README.md) ·
[Component comparisons](experiments/contrast/results.md) ·
[Where a better selector could help](experiments/contrast/availability.json)

A [post hoc comparison with all five controls](experiments/potential_workers/README.md#what-the-experiments-measure)
finds no consistent advantage over simpler teams. In a separate
[queue replay](experiments/contrast/queue_cost.json), at a shared ceiling
of 1.28 million tokens, the adaptive policy delivered 22.40 repairs on average,
the owner 16.87 and the team without local evolution 27.16. These averages
measure sensitivity to task order on archived trajectories.

**Earlier paired policy.** Each arm starts from the same rejected program for a given problem and model.
**Single** lets the owner retry. **Relay** admits a feasible pair, runs the
first worker, cancels the second on early success and otherwise permits a
sibling diagnostic. This [experimental admission rule](experiments/contrast_admission/run.py)
is separate from the default scheduler.

A strict success requires a completed submission, a passing live check, fresh
public and withheld checks on the final file, and compliance with all limits.
The denominator counts problem–model states. Each run uses one slot and one
of two endpoints, Ministral 3B or Qwen3.5 9B.

| Repair comparison | Single | Relay | Difference | Model attempts, Single → Relay | Tokens, Single → Relay |
|---|---:|---:|---:|---:|---:|
| [F · Exploratory](experiments/contrast_admission/report.json) | 46/143 | 59/143 | +9.09 pp | 309 → 490 | 993,484 → 938,435 |
| [G · New repair states](experiments/contrast_followup/report.json) | 24/67 | 35/67 | +16.42 pp | 129 → 203 | 434,054 → 400,939 |
| [H · Same states, larger outputs](experiments/contrast_capacity/report.json) | 28/67 | 36/67 | +11.94 pp | 139 → 201 | 507,303 → 415,020 |

In G, Relay won on 14 of 53 problems, lost on 3 and tied on 36 (two-sided
sign test, p = 0.0127). These problems were new to the repair comparison but
had appeared in earlier selection studies. Relay used **7.63% fewer tokens
and 57.36% more attempts**.
All 11 net additional successes came from MBPP+. Both arms scored 4/6 on
HumanEval+, so the requirement for gains on both corpora failed.

H doubled the per-request output ceiling from 1,500 to 3,000 tokens. The
six-attempt, 32,000-token, USD 0.005 and 105-second limits per arm stayed
fixed. The difference in H fell short of the statistical threshold (p = 0.115).
H reused the same problems as G.

**What did horizontal exchange contribute?** In F, the same paired schedule
without sibling diagnostics scored 55/143. Adding diagnostics raised that to
59/143. The 95% resampling range for the difference was −2.90 to +8.45
percentage points. The data leave the effect of the channel alone uncertain.

Other studies address different questions.

- [Early stopping](experiments/contrast/prospective/report.json) saved 57.6%
  of online generation tokens while matching the later exhaustive decision on
  all 90 gradable states. Both methods still delivered three incorrect programs.
  The study paid for the extra control requests.
- [Repository replay](experiments/contrast_transfer/README.md) uses archived
  verdicts for 500 SWE-bench Verified issues. It measures the value of knowing
  a verdict. It gives no live repository repair score for this harness.
- [Lean certificates](experiments/contrast/Certificate.lean) and the
  [requirements audit](experiments/swarm_validation/coverage.md) describe
  what has been checked. A consistent quality advantage across models, large
  projects and domains remains unproven.

## Offline replay

From the repository root or the extracted [replay archive](output/pdf/swarm-journal-replay.zip),
run the following command with Python 3.11 or later. It uses the standard
library, recomputes reported results from recorded outcomes and checks the
2,040 assignment rows across both ledgers. It also checks the four follow-up
experiments, program digests and queue replay. It makes no API calls and
executes no generated programs.

```sh
python3 -S experiments/contrast/check.py
```

To exercise the implementation from a development checkout, run these focused
tests. The command execution tests need a working system sandbox.

```sh
.venv/bin/python -m pytest -q tests/test_workflows.py tests/test_node_harness.py \
  tests/test_swarm_transfer.py tests/test_semantic_router.py tests/test_joint_swarm.py \
  tests/test_contrast.py tests/test_contrast_repair.py tests/test_retained_workers.py
```

## Other entry points

The [LangGraph assistant](src/graph/agent.py) powers the general assistant
workflow. Its [architecture](ARCHITECTURE.md), skills and benchmarks have a
different scope from the Swarm experiments above.

| Entry point | Purpose |
|---|---|
| `.venv/bin/sea` | Full-screen assistant and project chat |
| `.venv/bin/sea init` | Create project instructions and a local `.sea/` workspace |
| [Desktop](desktop.py) and [web interface](frontend/) | Interactive controls and runtime inspection |
| [HTTP service](src/interface/server.py), [Telegram](bot.py) and [browser extension](extension/) | Additional interfaces |
| [Training utilities](src/agent_train/README.md) | Optional offline work with trajectories, separate from normal inference |

For the general assistant, see the [interface and project conventions](ARCHITECTURE.md#cli-commands),
[skill manager](src/tools/), [memory implementation](src/memory/) and
[evaluation runners](src/eval/).

## Contributing

For a scheduler change, include a small reproducible task, the model and
limits, and a comparison from the same starting state. Report failed and
paused runs alongside successful ones. Keep withheld outcomes out of the
controller. For implementation changes, run the [offline checks](.github/workflows/check.yml)
and include a regression test.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE)
