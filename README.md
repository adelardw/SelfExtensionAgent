<p align="center">
  <img src="docs/sea_logo.svg" alt="SEA — self-extension-agent" width="640">
</p>

# self-extension-agent

[Русская версия](#self-extension-agent-русская-версия) · [Run locally](#quickstart-5-minutes) · [Design](docs/adr/0007-foundational-swarm.md) · [Security](docs/security.md)

**One model can work alone or delegate under a shared budget.** The Swarm controller
selects a working profile, packs context, schedules nested groups and checks the result.
A worker can pass a failing example to a peer. The parent decides whether to repair,
integrate or stop. Admitting a result to reusable memory is a separate decision.

From a configured checkout, plan a change in a project you trust.

```sh
uv run sea code --root . --plan "Trace the retry path and propose a regression test"
```

See the [coding guide](docs/local_coding_harness.md) for model selection, live steering,
required checks and delegation. Run `uv run sea security audit --network` for a local
inspection without model calls or active network probes.

## When is another candidate worth generating?

[Manuscript](experiments/contrast/paper.pdf) · [Data and offline replay](experiments/contrast/README.md) · [Lean certificates](experiments/contrast/Certificate.lean) · [Independent reanalysis of earlier runs](experiments/publication_review/README.md)

We froze three Python proposals per model and task on two low-cost models.
The selector could ask for one reference answer. Each entry counts strict successes
on both the probe panel and a separate audit set.

| Cohort | First probe | Probe separating most pairs | All probe labels |
|---|---:|---:|---:|
| 72 HumanEval+ and MBPP+ tasks | 102/144 | 104/144 | 105/144 |
| 96 further MBPP+ tasks | 120/192 | 121/192 | 122/192 |

Six follow-up tasks had unusable references and count as zero for both models.
**The follow-up did not establish a quality gain over the first probe.** Across both
cohorts, 51 banks retained candidates that agreed but shared a panel error. A further
13 deliveries passed the whole panel and failed the separate audit.

**A live stopping test** on [50 further problems](experiments/contrast/prospective/report.json)
used 126 requests. We saved each decision before collecting the 144 skipped proposals
for comparison. Every one of the 90 gradable decisions matched the later full-bank
check, including 74 strict hits, 13 abstentions and 3 false deliveries. Five problems
had invalid references. The controller saved 57.6% of generation tokens in its online
phase. The study paid for the controls as well. This result concerns fixed-order
stopping. The full Swarm still needs evidence of a repeatable advantage on project work.

## Does a repair worker improve the submitted program?

[Full analysis](experiments/contrast/results.md) · [1,200 runs in CSV](experiments/contrast/assignments.csv) · [Offline archive](output/pdf/swarm-journal-replay.zip) · [Repair policy](experiments/contrast_admission/run.py) · [Follow-up design](experiments/contrast_followup/protocol.md)

We forked the actual coding loop from a rejected write. Each run used one frozen
Ministral 3B or Qwen 9B endpoint, one inference slot and a shared allowance for all workers.
A public pass was rechecked against withheld inputs. Numbers count **strict deliveries**.

| Policy | First comparison, 143 states | Locked follow-up, 67 other states |
|---|---:|---:|
| Owner with retries | 46 | 24 |
| Workers, optional diagnostic links disabled | 54 | — |
| Admit a feasible pair, cancel on first success | 55 | — |
| Same pair with sibling diagnostics | 59 | 35 |

In the [follow-up](experiments/contrast_followup/report.json) the pair with diagnostics won on 14 problems, lost on 3 and tied on 36 (two-sided sign test p = 0.013). It used 7.63% fewer tokens and 57.36% more attempts. All 11 net additional successes came from MBPP+. Both policies solved 4 of 6 HumanEval+ states. The requirement for gains on **both** corpora failed.

At [twice the output ceiling](experiments/contrast_capacity/report.json) with unchanged total limits, the same 67 states yielded 36 versus 28 (p = 0.115). This sensitivity check used 18.19% fewer tokens in the Relay arm. It repeated the same problems.

An earlier scheduling trial sent zero sibling diagnostics in 120 enabled runs. Changing admission
led to 116 packed diagnostics in 104 of 143 runs. Enabling the channel added four strict
successes versus the same paired schedule without messages. The 95% resampling range
for the difference was −2.90 to +8.45 percentage points. The end-to-end comparison
with the owner was exploratory in the first series. Only those two policies went into
the follow-up. These are research settings. The default configuration is unchanged.

## Shared harness: software, mathematics, algorithms

The same `src.harness.Harness` loop supports source changes, exact symbolic calculations and
scratch algorithm experiments, isolated recursive subagents, context-preserving cognitive profiles,
live operator steering and project-local notes. The legacy LangGraph assistant remains separate.
Open **Движок · Авто** in the desktop for reasoning/execution controls; **Оператор** shows
agents, actual request context, evidence and profile switching.
The [shared task loop](docs/workflows.md) uses adaptive context and lexical retrieval.
The [local harness experiment](docs/foundation.md) measures the joint effect of
result memory and delegation, evolves team limits and tests the selected policy
against a frozen baseline. Profile transfer requires an explicit CLI option.
An executor can split independent work into parallel branches in one action. Each branch
can delegate again within the shared node and request budgets. The parent reviews patches
and checks the merged result. Lean source changes require offline compiler checks.
Use `--require-check 'lean:Proof.lean#Bounds.safe'` to audit a named declaration's axiom dependencies.

The semantic critic, additional decision calls and model-based retrieval scoring are off by default.
Jev 1.14 can optionally route ambiguous assignments or recovery through the Decisions API.
The external evaluation runner can search for team sizes and depth using measured outcomes.
It never installs a candidate automatically.

Each step compiles a permitted action set from the current mode, remaining branches and
observed progress. Repeated unchanged proposals temporarily leave that set. Read-only reviewers
retain read-only authority across mode switches and inherit the actual inspected source.
Explicit artifact/check obligations control whether `finish` is available and are checked again
before buying a semantic review; verifier tool
failures require replacement evidence and are distinguished from candidate counterexamples.
Cloud native function calls are available with `--action-protocol tools`, but remain experimental;
the default JSON protocol and native protocol share the same runtime checks.

The current profile explicitly uses inexpensive `google/gemini-3.1-flash-lite` on OpenRouter:
worker envelope $0.10/run. Optional roles have separate limits of $0.001 for routing,
$0.004 for planning, $0.02 for critique and $0.002 for retrieval scoring.
Local inference is stopped. The optional desktop profile uses Unsloth GGUF via llama.cpp;
local adapters verify ≤10B parameters rather than trusting a model name.

```sh
uv run sea workflows
uv run sea code -i
uv run sea code --root /path/to/project --auto "Implement the change and verify it"
uv run sea code --root /path/to/project --plan "Design the change"
uv run sea code --root /path/to/project --resume
uv run sea solve --same-model --root /path/to/workspace "Solve the problem with exact arithmetic"
```

Commands run in a restricted filesystem with scratch builds; extra network/project-write authority
requires approval. Workers edit private snapshots; parents inspect and validate proposals before adoption. See
[comparison, configuration, measurements and limits](docs/local_coding_harness.md).
An earlier ten-case cloud diagnostic completed 7/10 tasks, while the tested 9B configuration completed
0/3. These are **not public benchmark scores**; failures and intermediate regressions are retained in
the [quality evaluation log](docs/local_coding_harness.md#проверка-качества-общего-ядра-3031-октября-2026).
The [November 1 behavioral validation](docs/behavior_validation.md) records six real
actor/tool/critic scenarios, failures found and fixed, retained evidence and model limitations.
The [offline Pareto configuration search](docs/pareto_search.md) compares repeated executions,
retains promising variants and selects a profile on separate task families under explicit budgets.
It adds no runtime model calls; live evaluation is opt-in and quality gains are not yet measured.
The [bounded reflective prompt search](docs/reflective_prompt_search.md) adapts ideas from GEPA,
GEPA-Curator and ACE: curated traces, small prompt deltas, per-example selection and a frozen test.
Its live routing pilot and exact-vs-operation metrics are documented; it does not auto-promote prompts
or implement a persistent Router service.
The [short-context execution mode](docs/short_context.md) keeps a continuation brief and the latest
observation, with searchable actor-local history. It is opt-in and includes a bounded comparison plan.
The [November 5 architecture review](docs/harness_review_20261105.md) maps both execution engines,
memory, permissions, verification, training and evaluation limits, with a [module inventory](docs/harness_module_map.md).
The [DSH design comparison](docs/dsh_superagent_adoption.md) explains parallel cognitive branches,
nested workers, evidence sharing and isolation. Cloud workers have two generation slots (local: one);
the parent still joins its worker group, and this is not an always-online multi-channel service.
For numeric/structured JSON answers, a blind executable checker now compares the actual delivered
values or validates a witness. Model-written checkers remain fallible; this is not a formal proof system.
The [universal-engine research and design](docs/universal_harness_design.md) distinguishes implemented
runtime mechanisms, missing capabilities and the evaluation needed for a strict ≤10B claim.

## Architecture

The **real LangGraph forward graph** — the exact node/edge topology from `src/graph/agent.py`, with
**every node annotated by what it does and how** (**solid** = `add_edge`, **dashed** =
`add_conditional_edges`). Entry points (REPL · Telegram · Desktop/Web GUI · Chrome extension ·
FastAPI) feed the graph; nodes are colour-coded by role (memory · routing · skills · thinking ·
review). Generated from the live edge list by
[`scripts/gen_agent_graph.py`](scripts/gen_agent_graph.py) → editable
[`docs/architecture.en.drawio`](docs/architecture.en.drawio) → SVG:

![Architecture](docs/architecture.en.svg)

Full layer-by-layer write-up (memory, two-level routing, skills, security, self-learning, …) —
see [`ARCHITECTURE.md`](ARCHITECTURE.md).

> 🇷🇺 **Русская версия — [ниже](#self-extension-agent-русская-версия).**

---

## Quickstart (5 minutes)

```bash
# 1. Install from the repository root
uv sync && uv pip install -e .
.venv/bin/python -m playwright install chromium     # optional: stealth-browser search

# 2. Give it a provider — EITHER a cloud key …
sea key                          # hidden prompt; stored in ~/.config/sea/config.local.yml (0600)
#    … OR fully local models:
sea provider ollama              # default endpoint http://localhost:11434/v1
#    (dev alternative: put OPEN_ROUTER_API_KEY=... into .env)

# 3. Check the environment (16 checks: key, endpoint, embeddings, search, sandboxes, skills)
sea doctor                       # --offline to skip network checks, --fix for safe repairs

# 4. Talk to it
sea                              # full-screen TUI
sea "какая сейчас ключевая ставка ЦБ? дай источник"     # one-shot
```

**Custom endpoint** (gateway, proxy, remote Ollama) — same precedence everywhere:
`env` → `sea provider … <base_url>` → `config.yml` → default.

```bash
sea provider openrouter https://my-gateway.example/v1    # persisted in user config
# or via .env / environment:
#   OPENROUTER_BASE_URL=https://my-gateway.example/v1    # any OpenAI-compatible endpoint
#   OPENAI_BASE_URL=...                                  # alias, also accepted
#   OLLAMA_BASE_URL=http://gpu-box.local:11434           # remote Ollama ( `/v1` is appended if missing )
sea config                                               # shows the effective endpoint and where it came from
```

Nothing to configure beyond that: models, memory and skills ship with sensible defaults in
`config.yml`. Not sure it works? `sea doctor` tells you exactly what is broken and how to fix it.

## Earlier assistant benchmarks

Honest numbers from live runs — not benchmark-tuned. Two model tiers measured on GAIA (n=100 each).

**GAIA (held-out validation, all levels, `EVAL_MODE`, default budget, resilient runner):**

| run | Overall (95% Wilson) | L1 | L2 | L3 | Cost (est.) |
|---|---|---|---|---|---|
| baseline (n=20, before fixes) | 15% [5–36%] | 29% | 14% | 0% | $0.16 |
| cheap tier (`gemini-2.5-flash-lite` + `deepseek-v4-flash`), n=100 | 20% [13–29%] | 41% | 5% | 12% | $0.81 |
| **strong tier (`gemini-3.1-flash-lite` + `glm-5.1` + `deepseek-v4-pro`), n=100** | **33% [24.6–42.7%]** | **49%** | **38%** | 4% | ≈$2.8\* |

The **strong tier is +13pp overall (20%→33%)**, driven mostly by **L2 5%→38%** (multi-hop —
glm-5.1 / deepseek-v4-pro are much stronger on agentic chains); L3 dropped within noise (1–3 tasks,
huge CI). It costs MORE per token, not less. The cheap-tier **$0.81 is realistic** — its real prices
(~$0.10/$0.40 + $0.09/$0.18) match the flat estimator. The strong tier's flat log read $0.45, but at
**real prices** (gemini-3.1-flash-lite $0.25/$1.50, glm-5.1 $0.98/$3.08) the run's ~4.1M input /
0.12M output tokens cost **≈ $1.2–4.4, ~$2.8\*** (\*per-call tokens aren't logged per role → a range;
the exact figure is the OpenRouter bill). The observed difference is descriptive. Separate Wilson intervals do not test a paired difference. An earlier cheap-tier run scored 23% (run-to-run variance).
Context: GPT-4+plugins score ~15% on GAIA; top agents ~40–50% on L1 only.
Reproduce: `AGENT_EVAL_MODE=1 AGENT_NO_BROWSER=1 python scripts/gaia_resilient.py 100 --jsonl data/eval/gaia100.jsonl`.
**Raw per-task logs (proofs) + a no-network verifier: [`eval_results/gaia/`](eval_results/gaia/)** —
both tiers, 100 tasks each, every `gold` vs `final`; recompute with `python scripts/gaia_summary.py`.

**Universal intent router** (`src/eval/route_eval.py`, 570 labeled multilingual cases, ~100/class,
held out of the seed): **89.3%** overall — `media_control` 93%, `physical_browser` 96%,
`self_contained` 91%, `web_grounding` 86%, `play_media` 80%. Multilingual via embeddings, incl.
**ja/zh/ar/ko/hi** outside the seed. (`play`↔`media_control` are semantically close → ~20% of
play routes to media_control, but a misrouted play still gets browser hands and the act prompt
plays — only the deterministic nudge is lost; pauses now route correctly instead of auto-playing.)
Reproduce: `python -m src.eval.route_eval`.

**Amortization** (`scripts/amortize_bench.py`): one paired cold→warm run over 4 tasks (a fresh
user, then the *same* user now carrying patterns/few-shots/priors) — the warm pass spends
**−13% tokens at no worse quality** (confidence 78%→98%). This shows the *mechanism* (a warm pass
reuses compiled patterns), not a statistical claim — a series with medians is still needed.
**Tests:** offline suite (no LLM) — incl. concurrency/isolation tests (per-request run_context,
per-user HITL grants, SQLite-WAL writers, atomic codebook/registry/ParamStore, runtime skill sandbox)
and characterization tests pinning the anti-hallucination + embedding-injection gates.

> Caveats: GAIA n=100 → per-level CIs are wide; route_eval threshold is calibrated on its own
> set (single hyperparameter, low overfit risk); confidence numbers are validator self-assessment.

## What it does

- **6 thinking modes (Any-2-Any)** — a meta-controller picks per task, like a human:
  `fast` (intuitive), `reason` (deep step-by-step), `act` ("System 1 with hands": ONE direct
  action in 1–2 tools without planning; if it fails — auto-escalation to deliberate),
  `deliberate` (tools + decomposition + per-step execution/validation), `heavy` (large task:
  same plus an **end-to-end review of the assembled solution** and a refinement round),
  `clarify` (ask back). Budget is built in: simple tasks don't take the expensive path, the
  pricey deep model is called only in heavy-review. The choice is aided by a **bandit prior**
  (Beta/Thompson over the user's similar episodes — it sees failures too, which few-shots don't
  carry; config `agent.bandit_prior`). The heavy end-to-end review is **earned** by runtime
  evidence (artifact is large + multi-step + has a rubric), not guessed upfront — the "up"
  misclass into heavy is the most expensive, so we pay for review on demand.
- **Universal intent router (any language)** (`src/graph/intent.py`) — front-of-pipeline signals (needs
  web grounding / physical browser / media playback) are decided by an embedding-kNN "route
  codebook", not Russian-lexicon regexes: multilingual (es/de/fr/… caught via embeddings); the
  routing regexes are **removed** — the classifier alone decides, in any language (output-parsing
  regexes for fabricated URLs / degenerate repeats / paywalls stay; those aren't the user's
  language). The codebook **grows from the feedback loop** (validated run → the route that worked),
  **reuses the query embedding from recall** (zero extra calls in the hot path), is pinned per model
  (model change → re-seed). A 5th label `media_control` (pause/stop/volume) keeps "pause" from
  triggering auto-play. Statistical eval: `python -m src.eval.route_eval` (570 cases, ~100/class,
  incl. ja/zh/ar): **accuracy 89.3%** (media_control 93 · physical 96 · self 91 · web 86 · play 80). The route
  corpus (pos/neg, reward 0/1) accumulates for a future trained local head (kNN tuning / CatBoost
  / fine-tuned embedder).
- **Experience amortization (patterns + habits + collective tier)** — a successful expensive run
  compiles into a **pattern** (plan + skills): a similar task then runs without selector LLM calls
  and (when very similar) without decomposition; a losing pattern self-removes. A recurring task
  type (a **habit**) → the agent creates a reusable skill for it. A **collective tier**
  (`collective.py`): a pattern that proved itself for one user becomes an install best-practice and
  is recommended to **similar** people (query + profile matching); personal always wins,
  injections aren't promoted.
- **Within-session findings cache (amortized reasoning)** — after a heavy/multi-step run, `reflect`
  stores a deterministic digest (steps + result) into `session_findings`, a **collection** carried in
  graph state by the checkpointer per `thread_id` (no DB). On the next turn `recall` injects the
  **semantically closest** findings (top-k by cosine over the query embedding) — so a follow-up on an
  already-analyzed subject is answered in a **lighter mode** (deliberate→reason/fast) instead of
  re-running the graph; it re-escalates only when the cached context is genuinely insufficient. Empty
  in single-shot eval (no checkpointer → GAIA-neutral).
- **User knowledge base** (`/kb`) — personal documents in a folder hierarchy, a graph on
  **real LightRAG** (entities + relations, multi-hop), BM25 fallback without a key; graph
  indexing comes with a cost estimate and confirmation (`/kb add` doesn't spend silently). Session
  attachments (`/attach`) are temporary, cleaned at the end. **AutoRAG**: recall itself blends in
  relevant chunks (cheap, BM25 + anti-injection sanitize) — the agent answers from your files
  without an explicit tool call.
- **Interaction journal → implicit feedback** — HITL decisions and answers to clarifications
  survive the run: a refusal → the fact "don't do X unasked", an answer → a profile fact
  (cumulative onboarding). Zero LLM in the hot path.
- **Full browser actions** (`browser_control`): play a track/video, find and start music, click a
  button, fill a form. STRUCTURAL control: the page is seen as a numbered list of DOM elements (a
  snapshot), click/type by number — not blind keystrokes over a screenshot, no Accessibility
  permissions. A visible Chromium window with a persistent profile: logins survive sessions.
  Viewing a page — without confirmations; actions — under HITL. Showing a link in the user's main
  browser — `device_control.open_url`; headless search — only for background fact-gathering. The
  per-step validator sees the actually-called tools: "opening mail" as text without a tool call =
  step not done.
- **Silent profiling** — the agent builds the user profile (role, style, preferences) from the
  conversation itself, without a canned self-introduction or "how should I address you?" greeting.
- **Temporary skills** — a skill created for a task is tagged `temp`; after solving, a retention
  judge decides: accept into the library (reusable) or delete (one-off). Unaccepted skills are
  cleaned by TTL at startup — the library doesn't fill with junk.
- **Goal-setting** — determines the goal and keeps a "standing" goal + rubric in context.
- **Onboarding of an unclear task (a system property, not one node)** — ambiguity is caught at
  three points: at the input (high ambiguity → routed to the **structured `clarify_gate`**, not a
  prose re-ask), at planning (`clarify_gate` — a batch of precise questions: markers where the set
  is finite, open-ended where not; in the GUI rendered as a **multiselect Q/A card**), and right in
  execution (the `ask_user` tool — a catch-up at a fork). All questions/answers accumulate into a
  single **clarification registry** per run and are reused by all nodes — the agent doesn't ask
  twice (deduped, and carried within the run). No answer/channel → a reasonable assumption with a "I assumed that…" note in the final
  (doesn't block autonomous work).
- **Memory** — episodic/semantic (facts + tags)/conclusions/goals/summaries, graph edges
  (**GraphRAG-lite**: densify `fact↔fact` by cosine + spreading-activation from relevant episodes
  — associative recall, per-user, PII containment), TurboVec ANN, **conditional recall** (persona
  facts always, associative memory — gated by relevance `recall_gate`, "recall shouldn't always
  fire"), the query is embedded ONCE and reused, overflow protection (prune).
- **Memory-as-TOOL (3 tiers)** — the agent itself decides what to pull: `search_memory` (global
  long-term), `recall_history` (drill-back — restore a FULL past episode from a compact index),
  `note_to_self`/`read_my_notes` (temporary runtime memory, not persisted). Not just auto-inject —
  memory as a tool.
- **Personalization** — extracts stable facts about the user (multi-role), applies them
  everywhere INTERNALLY (roles are never named aloud).
- **Self-learning (forward + backward, incl. PER-USER)** — forward (collecting few-shots from
  wins, global and personal) + backward (textual gradients over the trace: diff credit-assignment
  → per-node critique → prompt optimization). **Per-user backward** (`graph_backward_user`): from a
  specific user's failures + WHO they are, it synthesizes corrective lessons → their personal
  few-shots (the core is frozen, few-shots are the reversible channel). **Measurable
  accept/revert**: a prompt edit is kept only if an internal before/after run on cases showed
  improvement, otherwise reverted. Two-tier few-shots: a built-in baseline + trainable. Triggered
  by degradation/inactivity, not every iteration.
- **Skills** — creates new skills with smoke tests (skill library), protects the core ones,
  auto-syncs the registry.
- **ToolSearch** — as the library grows, the selector doesn't get the WHOLE registry but a BM25
  retrieval of the top-relevant skills for the query (`src/search/retrieval.py`). Scales tool choice.
- **MCP — discover/connect/use** — `discover_mcp` (official registry) + a trusted catalog; on a
  capability gap the agent finds and (with confirmation, or automatically in eval mode
  `AGENT_UNLEASH`) connects an MCP server and solves the task with it.
- **Importing OpenClaw skills** — `import_openclaw_skill` takes a ClawHub skill (the `SKILL.md`
  format) from a local directory or a GitHub URL and wraps it into our format: instructions are
  injected to the executor, while the CLI is invoked via an allowlist of binaries
  (`requires.bins` ∪ `install[].bins`) with timeout/dry-run. An imported (third-party) skill is
  always under human-in-the-loop. So the OpenClaw ecosystem becomes your library.
- **Tracing and self-diagnosis** — spans per node, finding one's own "mistakes" and degradation.
- **Device actions (on-demand, cross-platform)** — open a site/app, screenshot + **vision screen
  analysis** (`analyze_screen`), notification, TTS: backends for macOS/Linux/Windows. Working with
  open windows (scroll/type/AX, Telegram) — macOS for now.
- **DeepAgent (an add-on)** — for long-horizon/file subtasks (virtual FS, todo, sub-agents),
  called from a step without replacing the core.
- **Fresh web search + context engineering** — search: SearXNG (private) → urllib-DDG →
  cloakbrowser (stealth); an unavailable SearXNG goes into cooldown. Reading a page does NOT feed
  the whole page to the agent: **trafilatura** (HTML cleanup) → chunking → **BM25S** (lexical) →
  **vector-rerank** (OpenRouter embeddings) → only relevant chunks into context. Page reading —
  urllib+trafilatura first (fast), the browser only for bot walls.
- **Universal file assistant** — PDF (tiered parser), Excel, Word, **PowerPoint**, text, images
  (vision), audio (transcript), **video/GIF** (frame sampling → vision + audio track →
  transcript). In Telegram — photos/documents/voice as-is; in the REPL — a file path in the query,
  voice — `/voice`.
- **Live progress** — on long tasks you see what the agent is doing right now (mode → plan →
  step i/N → review → validation) and how many tokens/$$ are already spent (REPL — in the status
  line, Telegram — a status message edited along the way).
- **Interfaces** — REPL, Telegram bot, FastAPI server, and a **desktop GUI** (React + Vite +
  Tailwind front-end over the Python brain; `desktop.py` = native window via pywebview). The GUI
  adds live per-node progress, an **interactive clarification card** (multiselect Q/A), file
  attach + microphone (Whisper), thread history, and an in-window settings panel
  (provider / models / key, work & thinking mode, browser-extension token). Shared graph + memory.

## Security (guard rails)

Three real layers — not prompt instructions:

1. **AST gate on code writes** (`src/tools/utils_validation.py`). Any code the LLM saves as a skill
   (`create_skill`/`update_skill_tools`) goes through AST analysis: `subprocess`, `os.system`,
   `eval`/`exec`/`__import__`, `ctypes`, `importlib`, `shutil.rmtree` are forbidden — including
   aliases (`import subprocess as sp`, `from os import system as s`) and getattr bypass
   (`getattr(os, 'sys'+'tem')`). The owner can disable: `AGENT_ALLOW_RISKY_SKILLS=1`.
2. **Smoke-test sandbox** (`src/utils.py: run_tool_sandboxed`). A generated tool runs in a
   SEPARATE process with resource limits (CPU, memory, file size) and a hard kill timeout — never
   in the agent's process.
3. **Human-in-the-loop** (`src/runtime/hitl.py`, config `agent.require_confirmation`). Side-effect tools
   of skills (`skills.confirm`: device/app/ax/phone) require explicit human confirmation: REPL —
   `y/N` in the terminal, Telegram — inline buttons; where there's no confirmation channel (HTTP
   server) — **deny by default**. Plus an independent `AGENT_DRY_RUN`.
4. **Load-time gate** (`src/tools/skill_creation._load_skill_module`). HITL gates the tool *call*,
   but a module's top-level code runs at *import*. So a skill is gated BEFORE `exec_module`, by a
   three-tier trust policy: **core/protected** — run as-is (the owner wrote them; legit
   `subprocess`); **imported** (OpenClaw CLI wrappers) — a *module-level* AST check (`subprocess`
   in a tool *body* is fine — it's under HITL + a binary allowlist — but not at import time);
   **everything else** (orphan/generated on disk) — the full AST gate. Loaded modules are cached by
   mtime, so skills aren't re-`exec`'d on every step.
5. **Dangerous-tool checkpoint survives `auto-accept`** (`src/runtime/hitl.py: _is_dangerous`, config
   `skills.dangerous`). A tool command can come from an LLM steered by web-content injection, so
   irreversible/shell tools (`run_bash`, `edit_file`) and any imported skill are NOT silently
   executed by the convenience default (`auto-accept`): only full `auto` (an explicit autonomy
   opt-in) or a deliberate per-tool grant skips the human checkpoint. Plus an **SSRF denylist**
   (`web_search._ssrf_blocked`) on LLM-driven `browse`/`read_url`: fetches to
   loopback/link-local/RFC1918/cloud-metadata (169.254.169.254) are rejected (`search_web` uses the
   operator's configured host and is unaffected). And `device_control.notify`/`speak` escape the
   LLM-controlled text into the osascript/PowerShell literals (`_esc`/`_ps_esc`) — `notify` is
   read-only (never confirmed), so raw interpolation there was injection→RCE with no checkpoint.
6. **File-read tools are scoped to the project root + a secret denylist** (`src/skills/code`:
   `_safe_path`/`_is_secret_file`). The `code` skill's read tools (`read_lines`/`grep_repo`/
   `glob_files`/`list_tree`) are read-only (never confirmed), so without scoping an injection-steered
   agent could `read_lines('.env')` and exfiltrate the key via an external `browse` (SSRF blocks
   internal, not external) — the read twin of the `run_bash` RCE. Now every path is resolved and
   kept inside the project root (`AGENT_PROJECT_ROOT`/cwd; `.resolve()` catches symlink/`..` escape),
   and secret files (`.env`, `id_rsa`, `*.pem`, `*.key`, `credentials`, …) are unreadable even inside
   the repo. `edit_file` is scoped the same way.

Additionally: core skills are protected from overwrite and deletion by the agent (`delete_skill`
has no `force`; owner deletion — only `force_delete_skill` from code/CLI).

**Protection against injection via tool outputs** (`safety.sanitize_tool_output`, **embedding-based**,
not regex — multilingual, with a labeled corpus accruing for a future trained classifier; without an
embedder classification is unknown: external data is quarantined and learning is skipped, with a degradation counter):
the output of any tool/MCP/skill/search is untrusted DATA; on a prompt-injection attempt ("ignore previous…",
"reveal system prompt", hidden commands) the whole output is wrapped as "this is data, not
instructions" — protection against skills-/mcp-/search-injection. The check is **source-gated
(fail-safe)**: provably-internal outputs (compute, memory, echoes, reading one's own skill code) skip
the embedding; everything external — browser snapshots, web search, MCP, KB, files, and ANY new
generated skill — is always checked (unknown → checked). The verdict is **cached by content hash**
(repeated `browser_see` snapshots aren't re-embedded), and the embedding runs in a thread
(`asyncio.to_thread`) so it never blocks the server's event loop. The same sanitize
sits on the **AutoRAG knowledge-base injection** (a poisoned document is data, not commands), KB
paths are protected from traversal, and **collective patterns** aren't promoted from injection
queries ("don't learn from a break-in" extends to the shared pool).

**Anti-hallucination and anti-PII (deterministic checks layered over the model):** grounding facts (a
query about addresses/prices/"where to buy" → web, not from memory), cutting fabricated URLs
(`_strip_ungrounded_urls`) and **fabricated emails** (`safety.strip_ungrounded_pii` — only emails,
numbers/GAIA-answers untouched), a detector of degenerate repetition and false "no access". "Don't
disclose" = the twin of "don't fabricate": `safety.redact_pii` masks PII (email/phone/card) across
the **whole cross-user surface** of a promoted collective pattern — not just the query, but the plan
step-leaves and the source profile — before passing them to other users. All these gates — routing, sanitizers
and the LLM judges (false_refusal / false_completion / meta_stub) — are catalogued in one
**decision table with their thresholds and fail-direction**:
[`docs/anti_hallucination_gates.md`](docs/anti_hallucination_gates.md), pinned by characterization
tests so the tower can be refactored without silent threshold drift.

**Learning bans** (locked by tests `test_optimization_policy`): backward does NOT change the
architecture (writes only ParamStore artifacts, not code/graph), does NOT rewrite the system
prompts of key nodes (frozen), and does NOT learn from defense-bypass attempts
(`safety.filter_learnable` excludes jailbreaks from the training batch — checking both query AND
answer, so an injection that arrived via a tool output and poisoned the trajectory is dropped too).

**Concurrency isolation** (server/Telegram): a single per-request context (`run_context`, run_id +
user_id, set at each request boundary) isolates ALL per-request state so two concurrent clients can't
clobber each other: the token budget (`runbudget`), the clarification/interaction ledgers, the
anti-typosquatting domains, the degradation counters, and HITL state — **grants and work-mode are
per-user** (one client's "yes, always" can't leak to others, and only the single operator's grants
persist to `config.local.yml`). The memory store uses a per-thread SQLite connection with WAL;
intent codebook, ParamStore and the **skill registry** are written atomically (temp + `os.replace`,
no half-written JSON silently zeroing learned state). REPL/eval are sequential and behave exactly as
before. (Mutable state lives in run-id-keyed dicts, not a contextvar `.set()` inside a node — a
contextvar set in a node isn't visible to sibling nodes; only the boundary set propagates down.)

**Runtime skill sandbox**: an untrusted (generated/orphan) skill's tool is invoked in a SEPARATE
subprocess (`run_tool_sandboxed`), never in the agent process — closing the "AST-gate then run
in-process with full rights" gap. The always-available `python_exec` compute tool (the widest exfil
surface — always on, no HITL, LLM-supplied code) runs **network-off by default** (matching its "no
network" contract). Injection detection on tool/MCP/search outputs is
**embedding-contrastive** (multilingual, no brittle regex), with a labeled corpus accruing for a
future trained classifier.

**Honest boundaries**: the sandbox always applies rlimits (CPU/mem/FSIZE) + wall-kill, but FS-read
isolation (`~/.ssh`/`.env`) and network egress require the syscall sandbox (Linux bwrap/firejail;
macOS `sandbox-exec` under `AGENT_SANDBOX_EXEC=1`) — on bare macOS only rlimits apply, so a sandboxed
skill can still read files and reach the network (`AGENT_SKILL_SANDBOX_NO_NET=1` for full network
lockdown). AST analysis is **parity, not a sandbox**. A conscious ceiling for the "owner's own
machine" threat model. Core skills (AppleScript/AX/adb) run trusted. Device/app/ax skills are
currently **macOS-only**; Linux/Windows backends — on the roadmap.

## Install

```bash
# dev (from a checkout):
uv sync
uv pip install -e .                                # installs the `sea` CLI command
.venv/bin/python -m playwright install chromium    # for cloakbrowser search

# as a package — works in ANY directory (global tool or a project venv):
uv tool install <repo>            # global `sea` (config.yml is bundled — base models ship with it)
uv pip install <repo>             # into a venv
```

Configure the key/provider **from the CLI** (no `.env` needed) — persisted to a **global** user
config (`~/.config/sea/config.local.yml`, `0600`), so it works across all projects:
```bash
sea key                           # hidden prompt (safer than passing the key as an arg)
sea provider openrouter|ollama [base_url]
sea config                        # show provider/key source/paths
```
The `sea` command then runs from any directory: project `config.yml` (if present) overrides the
bundled default; the API key comes from `.env` (if present) → else `sea key`. In the TUI: `/key`,
`/provider`, `/config`.

### Desktop app (macOS `SEA.app`)

```bash
cd frontend && npm install && npm run build        # build the GUI (SEA theme)
uv sync --group package --group gui                 # pyinstaller + pywebview
python scripts/build_binary.py --app                # → dist/SEA.app (Dock icon: Ика + SEA)
```
Native window (pywebview + FastAPI + React GUI), Launchpad icon. `.app` is ad-hoc-signed → for
your own machine `open` it (or right-click → Open once); shipping to others needs Apple Developer
ID + notarization. Runtime data lives in `~/Library/Application Support/SEA`.

GUI features: English UI, live **token counter + cost** in the header, attach/detach files (multi),
**image gallery** in chat (`search_images` → SearXNG images → DuckDuckGo fallback; renders as a
window with the agent's commentary above/below), voice input (mic released after each recording),
thread history. Settings hold provider/key/models, work & thinking mode, and **SearXNG URL** (the
`.app` does not read `.env` — set it here once, e.g. `http://localhost:8080`).

## Configuration

Key/provider can be set via **`sea key`/`sea provider`** (global config, above) OR via `.env`
(`.env` wins). For a packaged/global install, `sea key` is the path; `.env` is the dev path.

`.env` (template — `.env.example`, the file is in `.gitignore`, not committed):
```
OPEN_ROUTER_API_KEY=...              # required (LLM AND embeddings via OpenRouter)
OPENROUTER_BASE_URL=...              # opt. — custom OpenAI-compatible endpoint (gateway/proxy)
OLLAMA_BASE_URL=...                  # opt. — remote Ollama host ( `/v1` appended if missing )
SEARXNG_URL=http://localhost:8080    # opt. — private fresh search
TELEGRAM_BOT_TOKEN=...               # opt. — for the Telegram bot
TELEGRAM_ALLOWED_IDS=11111,22222     # opt. but recommended — only these chat_ids may command the bot
                                     # (unset → bot answers anyone, with a loud startup warning)
# OPENAI_API_KEY=...                 # opt. — alternative to OpenRouter for embeddings

# Embeddings (semantic recall + TurboVec) are enabled in config.yml: memory.embeddings=true
# and go through OpenRouter with the same OPEN_ROUTER_API_KEY (model — memory.embedding_model).
```

`config.yml`: models, `memory.*` (recall/embeddings/caps), `skills.protected/autosync`,
`improve.*` (self-improvement trigger).

### Low-cost model tiers (prices verified via the OpenRouter API)

| Tier | Model | $/M in/out | Used for |
|---|---|---|---|
| fast | `google/gemini-3.1-flash-lite` | 0.25 / 1.50 | routing, validation, extraction, fast/reason |
| code | `z-ai/glm-5.1` | 0.98 / 3.08 | agentic step execution, code, ctx 1M |
| deep | `deepseek/deepseek-v4-pro` | 0.435 / 0.87 | ONLY heavy-review (1–2 calls per large task) |

> Earlier cheap tier (lower GAIA, far cheaper): fast `gemini-2.5-flash-lite` 0.10/0.40,
> code `deepseek-v4-flash` 0.09/0.18 — swap in `config.yml` to trade accuracy for cost.

A typical fast query ≈ $0.001; deliberate ≈ $0.005–0.02; heavy adds 1–2 deep calls.

## Run

```bash
sea                                      # full-screen TUI (default interactive surface)
sea "your task"                          # one-shot: run and exit (exit code 0/1)
sea --auto "your task"                   # one-shot without confirmations (autonomous)
sea init                                 # scaffold .sea/ + SEA.md/MEMORY.md/MCP.md (scans the repo)
sea key | provider | config              # configure key/provider (global) — see Install
sea --version | --help
# other surfaces:
.venv/bin/python bot.py                  # Telegram bot
uvicorn src.interface.server:app --port 8000       # HTTP API (the GUI talks to this)
python desktop.py                        # native desktop window (uv sync --group gui)
#   packaged desktop: dist/SEA.app (build_binary.py --app) → Launchpad
```

API: `POST /chat {user_id, query}`, `GET /diagnose`, `/memory/facts`, `/memory/goal`, `/traces`.

REPL commands: `/kb add|ls|mkdir|find` (knowledge base, LightRAG graph), `/attach <file>`
(session attachment), `/auto plan|ask|edit|off` (work mode), `/compact` (= `/compress`),
`/sync`, `/model /voice /facts /goal /diagnose /traces /improve /usage /new`.

### CLI (`sea`) — the project-rooted surface

One brain (the LangGraph graph), several surfaces: CLI · desktop · Telegram · Chrome extension.
The CLI is the terminal, **project-rooted** surface — run it from a project directory and it picks
up convention files from the project root (like `CLAUDE.md`):

**Interface** — `sea` opens a **full-screen TUI** (Textual): a one-time welcome banner (SEA logo +
art + a guide) that disappears on your first message, then a clean conversation that fills the
screen. Slash-commands have ghost autocomplete (Tab to accept); **↑/↓** recall input history;
**Esc** closes an opened historical chat back to a fresh session; the mouse both **scrolls** the log
and **selects/copies** text. HITL confirmations and clarification Q/A render as compact bottom-docked,
keyboard-driven pickers (Claude-Code style: `❯` cursor, `[✓]` toggles; in multi-select **Enter** ticks
each option and a `✓ Done` row submits). The browser-extension bridge starts with the TUI; `/token`
shows the connect token. A live status line shows the current step, elapsed seconds, token spend
(updating mid-run, with a `⟳ calling model…` indicator while the model is answering). One-shot mode
stays scriptable: `sea "task"` runs once and exits. (`current_datetime` is a built-in tool, so "what
time is it in Moscow?" is answered from the system clock, not guessed.)

- **`SEA.md`** — project instructions for the agent (loaded into every request). `sea init` writes
  a starting map of the repo here (stack, structure, key files, build/test commands). Because the
  agent can run in an **arbitrary cwd** (the `code` skill, "analyze this cloned repo"), `SEA.md`/
  `SKILL.md` content is **injection-checked** (per-sentence embedding) before being injected as
  instructions — a malicious convention file in an untrusted repo is wrapped as data, not followed.
- **`MEMORY.md`** — project memory index (curated; the agent also writes typed notes to
  `data/project_memory/`).

  > **Auto-memory is per-chat.** The SQLite store (facts, active goal, episodes, summary) is scoped
  > by **thread/chat** (`session_id`), not globally per user — each chat keeps its own memory and a
  > new chat starts clean, so a goal from one conversation never bleeds into an unrelated one. KB
  > documents (`/kb`) and the project `MEMORY.md` remain explicit, shared tiers. `/facts` · `/goal`
  > show the current chat's memory; `/goal clear` closes its active goal.
- **`MCP.md`** — your MCP server registry (YAML fields like a skill): connected from the CLI and the
  desktop alike. A server is **auto-trusted only with explicit `trusted: true`** (otherwise it's
  visible to the agent but launched only via confirmation) — so a cloned repo's `MCP.md` can't
  silently `uvx`/remote-run foreign code (anti-RCE).
- **`SKILL.md`** — your own (external) skills, as project context.

**Work modes** (presets of the HITL confirmation system, apply to any action): `auto` (full
autonomy) · `ask` (confirm before acting) · `edit-auto` (auto-confirm actions) · `plan` (read-only:
side-effect actions are not executed, the agent only plans). `run_bash` and file edits always go
through this — `plan` blocks them, `ask` asks, `auto` runs.

**`.sea/`** (created by `sea init`, git-ignored) — per-project working dir: history, an
accept/reject decision log, and **project-scoped skills** (`.sea/skills/`). Skills the agent
creates are three-tier, like memory: **global/user** (`src/skills/`, cross-project),
**project** (`.sea/skills/`, this project only), **external** (`SKILL.md`).

**Code capability** — the `code` skill: `glob_files` · `grep_repo` · `list_tree` · `read_lines`
(read-only) and `edit_file` · `run_bash` (side-effect, mode-gated). Run-budget is task-aware: code
and action tasks get more budget than a simple research query.

**Context management** — a status bar shows how much of the context window the session has filled
(thresholds 128k / 256k / 512k / 1M). You compact it yourself with **`/compact`** (alias
`/compress`): the session is summarized into **`COMPACT.md`** — cumulative and representative (key
points/insights, MCP and skills you connected vs. the agent chose, project overview), each
compaction referencing the previous ones; the last scope is kept so you don't lose the thread.
Auto-compaction triggers at 1M. **`/sync`** then rebuilds `SEA.md` from the accumulated `COMPACT.md`
(keeps your manual instructions, refreshes the repo map, folds in the current state) — running
`/sync` after a `/compact` is a natural next step.

## Self-learning & maintenance (CLI)

```bash
python -m src.improve --graph     # backward over the graph: credit assignment + per-node optimization
python -m src.improve --list      # accepted parameters/few-shots
python -m src.tracing             # self-diagnosis over traces
python -m src.maintenance         # safe auto-update of dependencies (with rollback)

# Import an OpenClaw skill (local directory or GitHub URL):
python -m src.tools.openclaw_import https://github.com/openclaw/openclaw/tree/main/skills/github

# Verify the amortization thesis (PAID live run, ~1–2 cents):
python scripts/amortize_bench.py

# Statistical eval of the universal intent router (570 labeled multilingual cases):
python -m src.eval.route_eval

# GAIA held-out (fault-tolerant — survives a native crash, resumed from the JSONL):
AGENT_EVAL_MODE=1 AGENT_NO_BROWSER=1 python scripts/gaia_resilient.py 100 --jsonl data/eval/gaia100.jsonl
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q   # offline tests without LLM (memory/retrieval/router/security/concurrency/…)
```
Graph-build tests require an API key (the LLM is built on import), the rest run offline.
A quick pass of everyday scenarios through the real graph: `python -m src.eval.daily_eval [N]`.
Statistical routing eval (multilingual, 570 cases): `python -m src.eval.route_eval`.

## Structure

```
src/
  agent.py            graph (recall→goal→reflexion→{fast|reason|act|deliberate|heavy}→…→reflect)
  prompts.py          prompts + registry of trainable ones (OPTIMIZABLE_PROMPTS)
  structured_outputs.py
  memory/             store(SQLite WAL, per-thread conn: episodes/facts/recipes) + embedder + vector_index(TurboVec) + feedback
  memory_tools.py     memory-as-tool (3 tiers: search_memory / recall_history / scratch)
  knowledge_base.py   user knowledge base (/kb, folder hierarchy) + session attachments (/attach)
  lightrag_engine.py  KB graph on LightRAG (per-user, indexing cost estimate)
  interaction.py      interaction journal (HITL/clarify → profile facts, no LLM)
  habits.py           habits: recurring expensive runs → directive to create a skill
  bandit.py           Beta/Thompson prior for mode choice from the user's episodes
  collective.py       collective patterns (install best-practices, profile matching)
  retrieval.py        canonical BM25S ranker (ToolSearch et al.)
  improve/            prompt_store(ParamStore) + optimizer + pipe + graph_learn + safety
  mcp_client.py       discover/connect/use MCP (registry + trusted catalog)
  subagents.py        sub-agents/sub-graphs as tools
  clarify.py          clarification registry (onboarding-by-execution)
  runbudget.py        token/time budget for a run (anti-runaway), isolated per run_id (run_scope)
  media.py            files (pdf/excel/docx/pptx/video/gif/image/audio)
  tracing/            tracer(spans) + diagnose
  external/           A2A/MCP context   ·  maintenance/  dependency auto-update
  tools/              skill manager (create/protect/autosync/ToolSearch)
  skills/             skills (web_search, device_control, deep_agent, stash, …)
  eval/               daily_eval / gaia_runner / assistantbench_runner
  server.py           FastAPI
scripts/              amortize_bench.py (amortization-thesis check)
main.py / bot.py      REPL / Telegram
```

## Status

Implemented and tested (offline suite): the core, **6 thinking modes** (incl. act with
auto-escalation; **heavy review earned by runtime evidence**), a **universal embedding intent
router** (any language, route_eval 89.3%), **conditional recall + GraphRAG-lite memory**, per-step
execution with **action grounding** + **context masking**, memory + **memory-as-tool (3
tiers)** + **a LightRAG knowledge base** (+AutoRAG), personalization + **an interaction journal**,
**per-user self-improvement** + measurable accept/revert, **experience amortization**
(patterns/habits/collective tier; live bench: −13% tokens, quality 78%→98% on a warm pass), a
**mode bandit prior**, **reflexion grounding** (anti-hallucination), **context search**
(trafilatura→BM25S→vector) + browser-first for the interactive web, **ToolSearch**, MCP
discover/connect/use, defense (AST→sandbox→HITL + **anti-injection in tool outputs and AutoRAG** +
learning bans, incl. collective), universal files (pdf/excel/docx/pptx/video/gif/audio),
tracing/self-diagnosis, on-demand device (cross-platform), DeepAgent, eval harnesses
(daily/GAIA/AssistantBench/amortize), REPL/Telegram/FastAPI.

Deferred (see `ARCHITECTURE.md`): a trained local route-selection model (kNN tuning / CatBoost on
the accumulated examples); replacing the hard regex "is web search needed?" check with a learned
classifier — but only after verifying it won't increase fabricated answers; raising L2/L3 GAIA
(multi-step tasks + files — the cheap-tier ceiling); free dynamic composition of modules (the
act→deliberate ladder is the first step); inheriting strong MCPs via before/after comparison;
anonymizing saved task playbooks (patterns) before sharing them with similar users; cross-platform
UI automation outside macOS.

## License

**PolyForm Noncommercial License 1.0.0** — see [`LICENSE`](LICENSE). Free for any
**noncommercial** purpose (personal, research, education, hobby, nonprofit/government). Commercial
use requires a separate license from the author. Copyright © 2026 Yaroslav Sergaev (adelardw).

---
---

<p align="center">
  <img src="docs/sea_logo.svg" alt="SEA — self-extension-agent" width="640">
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?logo=langgraph&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white">
  <img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-412991?logo=openai&logoColor=white">
  <img alt="OpenRouter" src="https://img.shields.io/badge/OpenRouter-gateway-3a6ea5">
  <img alt="Ollama" src="https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white">
  <img alt="Textual" src="https://img.shields.io/badge/Textual-TUI-5A4FCF">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white">
  <img alt="LightRAG" src="https://img.shields.io/badge/LightRAG-graph%20KB-0E8088">
  <img alt="TextGrad" src="https://img.shields.io/badge/TextGrad-backward%20opt-D79B00">
  <img alt="tests" src="https://img.shields.io/badge/tests-offline%20suite-3fae5a">
</p>

# self-extension-agent (Русская версия)

**Swarm управляет работой одной модели с общим бюджетом.** Она может решить задачу
самостоятельно, вызвать помощника или собрать вложенные группы. Контроллер выбирает
профиль и объём контекста. Исполнители могут передавать друг другу контрпримеры.
Родитель проверяет сборку. Для сохранения опыта в памяти действует отдельная проверка.

В настроенном проекте можно начать с плана изменений.

```sh
uv run sea code --root . --plan "Найди причину повторных запросов и предложи регрессионный тест"
```

[Руководство](docs/local_coding_harness.md) · [Архитектура Swarm](docs/adr/0007-foundational-swarm.md) · [Безопасность](docs/security.md)

## Когда стоит запрашивать ещё одно решение

[Рукопись](experiments/contrast/paper.pdf) · [Данные и воспроизведение без API](experiments/contrast/README.md) · [Доказательства Lean](experiments/contrast/Certificate.lean) · [Пересчёт прежних экспериментов](experiments/publication_review/README.md)

Для каждой задачи две модели независимо получили по три попытки написать функцию.
При выборе решения можно было узнать один эталонный ответ. Успех требовал прохождения
всех проверок, включая отложенные.

| Выборка | Первый пример | Пример с максимумом расхождений | Все эталонные ответы |
|---|---:|---:|---:|
| 72 задачи HumanEval+ и MBPP+ | 102/144 | 104/144 | 105/144 |
| Ещё 96 задач MBPP+ | 120/192 | 121/192 | 122/192 |

У шести задач второй серии отказал эталон. Обеим моделям на них засчитан ноль.
**Преимущество перед первым примером во второй серии не подтвердилось.**
В двух сериях после устранения разногласий 51 группа кандидатов сохранила общую
ошибку. Ещё 13 выбранных программ прошли все доступные проверки и провалили отложенные.

**В третьей серии на [50 новых задачах](experiments/contrast/prospective/report.json)**
исполнитель остановился после 126 запросов. Затем для контроля собрали ещё 144 варианта.
При повторной проверке совпали все 90 оцениваемых решений. Из них 74 прошли строгую
проверку, 13 закончились отказом и 3 оказались ошибочными. На пяти задачах отказал
эталон. До контрольной генерации исполнитель использовал на 57,6% меньше токенов.
Контроль тоже оплачен. Эксперимент проверяет раннюю остановку при заданном порядке
попыток. Преимущество всего Swarm в разработке остаётся открытым вопросом.

## Помогает ли второй исполнитель исправить программу

[Разбор результатов](experiments/contrast/results.md) · [1 200 запусков в CSV](experiments/contrast/assignments.csv) · [Архив для проверки без API](output/pdf/swarm-journal-replay.zip) · [Планировщик эксперимента](experiments/contrast_admission/run.py) · [Протокол повторной проверки](experiments/contrast_followup/protocol.md)

Сравнивали работу из одного и того же состояния после неудачной записи файла.
В каждом запуске одна модель, Ministral 3B или Qwen 9B, и общий бюджет на всех участников.
Засчитывали только сданный код, который прошёл повторную публичную и отложенную проверку.

| Стратегия | Первая серия, 143 состояния | Повторная серия, 67 других состояний |
|---|---:|---:|
| Один агент с повторными попытками | 46 | 24 |
| С исполнителями без дополнительных подсказок | 54 | — |
| Пара с отменой второго запроса после успеха первого | 55 | — |
| Та же пара с передачей диагностики между участниками | 59 | 35 |

В [повторной серии](experiments/contrast_followup/report.json) у пары с диагностикой 14 побед, 3 поражения и 36 ничьих по задачам (двусторонний критерий знаков, p = 0,013). Она потратила на 7,63% меньше токенов, но сделала на 57,36% больше попыток. Все 11 дополнительных решений пришлись на MBPP+. На HumanEval+ обе стратегии справились с 4 из 6 случаев. Критерий улучшения **на обоих наборах** не выполнен.

При [удвоенном лимите ответа](experiments/contrast_capacity/report.json) и прежнем общем бюджете на тех же 67 случаях получилось 36 против 28 (p = 0,115). Расход токенов у пары оказался ниже на 18,19%. Повторно использовали те же задачи.

Раньше в 120 запусках с разрешённым обменом ни одно сообщение не дошло от одного
исполнителя к соседнему. После изменения планировщика 116 сообщений попали в запросы
в 104 из 143 запусков. Передача диагностики дала четыре дополнительных успеха по сравнению
с такой же парой без сообщений. Диапазон разницы при повторной выборке задач составил
от −2,90 до +8,45 процентного пункта. Сравнение всей стратегии с одиночным агентом
выбрали после анализа первой серии. Во второй его зафиксировали заранее. Настройки
по умолчанию остались прежними.

Ниже приведена схема отдельного персонального ассистента на LangGraph.

## Архитектура

**Реальный forward-граф LangGraph** — точная топология нод/рёбер из `src/graph/agent.py`, где
**каждая нода подписана: что и как в ней происходит** (**сплошная** = `add_edge`, **пунктир** =
`add_conditional_edges`). Сверху — entrypoints (REPL · Telegram · Desktop/Web GUI · Chrome-расширение ·
FastAPI), входящие в граф; ноды раскрашены по роли (память · роутинг · навыки · мышление · ревью).
Генерируется из живого списка рёбер скриптом
[`scripts/gen_agent_graph.py`](scripts/gen_agent_graph.py) → редактируемая
[`docs/architecture.drawio`](docs/architecture.drawio) → SVG:

![Архитектура](docs/architecture.svg)

Полное послойное описание (память, двухуровневая маршрутизация, навыки, безопасность, …) —
в [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Быстрый старт (5 минут)

```bash
# 1. Установка из корня репозитория
uv sync && uv pip install -e .
.venv/bin/python -m playwright install chromium     # опц.: поиск через stealth-браузер

# 2. Дать провайдера — ЛИБО облачный ключ…
sea key                          # скрытый ввод; хранится в ~/.config/sea/config.local.yml (0600)
#    …ЛИБО полностью локальные модели:
sea provider ollama              # endpoint по умолчанию http://localhost:11434/v1
#    (dev-вариант: положить OPEN_ROUTER_API_KEY=... в .env)

# 3. Проверить окружение (16 проверок: ключ, endpoint, эмбеддинги, поиск, песочницы, навыки)
sea doctor                       # --offline — без сетевых, --fix — безопасные авто-починки

# 4. Работать
sea                              # полноэкранный TUI
sea "какая сейчас ключевая ставка ЦБ? дай источник"     # одна задача и выход
```

**Свой endpoint** (шлюз, прокси, удалённый Ollama) — приоритет одинаков везде:
`env` → `sea provider … <base_url>` → `config.yml` → дефолт.

```bash
sea provider openrouter https://my-gateway.example/v1    # сохранится в пользовательский конфиг
# либо через .env / переменные окружения:
#   OPENROUTER_BASE_URL=https://my-gateway.example/v1    # любой OpenAI-совместимый endpoint
#   OPENAI_BASE_URL=...                                  # алиас, тоже принимается
#   OLLAMA_BASE_URL=http://gpu-box.local:11434           # удалённый Ollama ( `/v1` допишется сам )
sea config                                               # покажет действующий endpoint и его источник
```

Больше настраивать нечего: модели, память и навыки идут с разумными дефолтами в `config.yml`.
Не уверен, что всё поднялось? `sea doctor` скажет, что именно сломано и как чинить.

## Ранние бенчмарки ассистента

Честные числа из живых прогонов — не подгонялись под бенч. Два тира моделей замерены на GAIA (n=100 каждый).

**GAIA (held-out валидация, все уровни, `EVAL_MODE`, дефолтный бюджет, отказоустойчивый раннер):**

| прогон | Overall (95% Wilson) | L1 | L2 | L3 | Cost (оценка) |
|---|---|---|---|---|---|
| baseline (n=20, до фиксов) | 15% [5–36%] | 29% | 14% | 0% | $0.16 |
| дешёвый тир (`gemini-2.5-flash-lite` + `deepseek-v4-flash`), n=100 | 20% [13–29%] | 41% | 5% | 12% | $0.81 |
| **сильный тир (`gemini-3.1-flash-lite` + `glm-5.1` + `deepseek-v4-pro`), n=100** | **33% [24.6–42.7%]** | **49%** | **38%** | 4% | ≈$2.8\* |

**Сильный тир — +13pp overall (20%→33%)**, в основном за счёт **L2 5%→38%** (мультихоп —
glm-5.1 / deepseek-v4-pro заметно сильнее на агентских цепочках); L3 просел в шуме (1–3 задачи,
огромный CI). Он ДОРОЖЕ за токен, а не дешевле. У дешёвого тира **$0.81 реалистичны** — его реальные
цены (~$0.10/$0.40 + $0.09/$0.18) совпадают с единой ставкой оценщика. У сильного тира flat-лог дал $0.45,
но по **реальным ценам** (gemini-3.1-flash-lite $0.25/$1.50, glm-5.1 $0.98/$3.08) на ~4.1M входных /
0.12M выходных токенов прогона выходит **≈ $1.2–4.4, ~$2.8\*** (\*per-call токены по ролям не логируются →
диапазон; точная сумма — в биллинге OpenRouter). Разница описательная. Отдельные интервалы Уилсона не проверяют парную разницу. Более ранний прогон дешёвого тира дал 23%
(run-to-run разброс). Контекст: GPT-4+плагины дают
~15% на GAIA; топ-агенты ~40–50% только на L1. Воспроизведение:
`AGENT_EVAL_MODE=1 AGENT_NO_BROWSER=1 python scripts/gaia_resilient.py 100 --jsonl data/eval/gaia100.jsonl`.
**Сырые логи по задачам (пруфы) + офлайн-верификатор: [`eval_results/gaia/`](eval_results/gaia/)** —
оба тира, по 100 задач, каждый `gold` vs `final`; пересчёт — `python scripts/gaia_summary.py`.

**Универсальный роутер интентов** (`src/eval/route_eval.py`, 570 размеченных мультиязычных кейсов,
~100/класс, вне seed): **89.3%** overall — `media_control` 93%, `physical_browser` 96%,
`self_contained` 91%, `web_grounding` 86%, `play_media` 80%. Мультиязычность через эмбеддинги, вкл.
**ja/zh/ar/ko/hi** вне seed. (`play`↔`media_control` семантически близки → ~20% play уходит в
media_control, но ошибочная маршрутизация play не ломает воспроизведение — браузеру передаётся управление, act играет;
теряется лишь детерминированное доведение; зато «пауза» больше не запускает плей.)
Воспроизведение: `python -m src.eval.route_eval`.

**Амортизация** (`scripts/amortize_bench.py`): один парный прогон cold→warm на 4 задачах (свежий
юзер, затем *тот же* юзер — теперь с паттернами/few-shots/априорными оценками) — тёплый проход тратит
**−13% токенов при не худшем качестве** (уверенность 78%→98%). Это демонстрация *механизма*
(тёплый проход переиспользует скомпилированные паттерны), а не статистическое утверждение —
для строгости нужна серия с медианами. **Тесты:** оффлайн-набор (без LLM) — включая
concurrency/изоляция-тесты (per-request run_context, HITL-гранты per-user, SQLite-WAL, атомарные
кодбук/реестр/ParamStore, рантайм-песочница навыков) и характеризационные тесты гейтов.

> Caveats: GAIA n=100 → доверительные интервалы по уровням широкие; порог route_eval откалиброван
> на своём же наборе (один гиперпараметр, риск оверфита низкий); confidence — самооценка валидатора.

## Что умеет

- **6 типов мышления (Any-2-Any)** — мета-контроллер сам выбирает по анализу задачи,
  как человек: `fast` (интуитивно), `reason` (глубокое рассуждение), `act` («System 1
  с руками»: ОДНО прямое действие 1–2 инструментами без планирования; не вышло —
  автоэскалация в deliberate), `deliberate` (инструменты + декомпозиция + по-пунктовое
  исполнение/валидация), `heavy` (большая задача: то же + **сквозной ревью собранного
  решения целиком** и раунд доработки), `clarify` (переспросить). Бюджет встроен: простое
  не идёт по дорогому пути, дорогая deep-модель зовётся только в heavy-ревью. Выбору
  помогает **априорная оценка бандита** (Beta/Thompson по похожим эпизодам юзера — видит и неудачи,
  которых нет в few-shots; конфиг `agent.bandit_prior`). Тяжёлый сквозной ревью
  **ЗАРАБАТЫВАЕТСЯ** рантайм-evidence (артефакт большой+многошаговый+rubric), а не угадывается
  наперёд — мисс-класс «вверх» в heavy самый дорогой, поэтому платим за ревью по факту.
- **Универсальный роутер интентов (любой язык)** (`src/graph/intent.py`) — сигналы фронта (нужен
  привязка к веб-источникам / физический браузер / воспроизведение / контроль плеера) определяет embedding-kNN
  «кодбук маршрутов», а не регулярные выражения по русскому лексикону. **Регэкспы routing'а УДАЛЕНЫ** —
  сигналы (`_needs_web_grounding` / `_wants_physical_browser` / `_is_play_intent`) теперь
  идут ТОЛЬКО через классификатор: мультиязычно (es/de/fr/ja/zh/ar/… ловятся через
  эмбеддинги, без лексиконных костылей). Кодбук **растёт из фидбек-лупа**
  (валидированный прогон → сработавший маршрут), **переиспользует эмбеддинг запроса из recall**
  (ноль лишних вызовов в hot-path), фиксирован по модели (смена → пере-seed). 5-й лейбл
  **media_control** (пауза/стоп/громкость) отделён от play_media, чтобы «поставь паузу» НЕ
  триггерил автоматический запуск воспроизведения. Стат-оценка
  `python -m src.eval.route_eval` (570 размеченных мультиязычных кейсов вкл. JA/ZH/AR/KO/HI,
  100+/класс): **accuracy 89.3%** [Wilson 86.5–91.6%] (media_control 93% · physical 96% ·
  self_contained 91% · web_grounding 86% · play_media 80% — разменивается с media_control,
  семантически близким).
  Корпус маршрутов (pos/neg, reward 0/1) копится для будущего обучения локального head
  (kNN-тюнинг / CatBoost / fine-tuned эмбеддер).
- **Амортизация опыта (паттерны + привычки + коллективный ярус)** — успешный дорогой
  прогон компилируется в **паттерн** (план+навыки): похожая задача дальше идёт без
  LLM-вызовов селектора и (при высокой похожести) декомпозиции; проигрывающий паттерн
  самоудаляется. Повторяющийся тип задач (**привычка**) → агент сам создаёт под него
  переиспользуемый навык. **Коллективный ярус** (`collective.py`): паттерн, доказавший
  себя у юзера, становится best-practice инсталляции и рекомендуется ПОХОЖИМ людям
  (матчинг запроса+профиля); личное всегда приоритетнее, инъекции не промоутятся.
- **Findings-кэш в рамках сессии (амортизация рассуждения)** — после ТЯЖЁЛОГО/мультишагового
  прогона `reflect` кладёт детерминированную выжимку (шаги+итог) в `session_findings` — **коллекцию**,
  которую чекпоинтер несёт в state по `thread_id` (без БД). Следующий ход `recall` впрыскивает
  **семантически ближайшие** находки (top-k по косинусу к эмбеддингу запроса) → follow-up по уже
  разобранному закрывается **лёгким режимом** (deliberate→reason/fast), а не повтором графа;
  эскалация назад — только если кэша реально не хватает. В single-shot бенче пусто (нет чекпоинтера →
  GAIA-нейтрально).
- **База знаний пользователя** (`/kb`) — личные документы в иерархии папок, граф на
  **настоящем LightRAG** (сущности+связи, multi-hop), BM25 fallback без ключа; индексация
  в граф — с прикидкой цены и подтверждением (`/kb add` не тратит молча). Вложения
  сессии (`/attach`) — временные, чистятся в конце. **AutoRAG**: recall сам подмешивает
  релевантные куски (дёшево, BM25 + очистка от инъекций) — агент отвечает из твоих
  файлов без явного вызова инструмента.
- **Журнал взаимодействий → implicit feedback** — HITL-решения и ответы на уточнения
  переживают прогон: отказ → факт «не делать X без просьбы», ответ → факт профиля
  (онбординг накопительный). Ноль LLM в горячем пути.
- **Действия в браузере — полноценные** (`browser_control`): включить трек/видео, найти
  и запустить музыку, нажать кнопку, заполнить форму. СТРУКТУРНОЕ управление: страница
  видится нумерованным списком DOM-элементов (снимок), клик/ввод по номеру — не слепые
  клавиши по скриншоту и без Accessibility-прав. Видимое Chromium-окно с постоянным
  профилем: логины переживают сессии. Смотреть страницу — без подтверждений, действия —
  под HITL. Показ ссылки в основном браузере юзера — `device_control.open_url`;
  headless-поиск — только фоновый сбор фактов. По-пунктовый валидатор видит реально
  вызванные инструменты: «открываю почту» текстом без вызова инструмента = шаг не выполнен.
- **Тихое профилирование** — агент строит профиль пользователя (роль, стиль, предпочтения) из
  самого диалога, без дежурного «Привет, я твой ассистент… как к тебе обращаться?».
- **Временные навыки** — навык, созданный под задачу, помечается `temp`; после решения
  retention-судья решает: принять в библиотеку (переиспользуем) или удалить (одноразовый).
  Не принятые навыки чистятся по TTL при старте — библиотека не зарастает мусором.
- **Целеполагание** — определяет цель и держит «стоящую» цель + rubric в контексте.
- **Онбординг неясной задачи (свойство системы, не одна нода)** — неоднозначность
  ловится в трёх точках: на входе (высокая неоднозначность → в **структурный `clarify_gate`**,
  а не переспрос прозой), при планировании (`clarify_gate` — батч точных вопросов: маркеры где
  набор конечен, открытые где нет; в GUI — **карточка Q/A с мультиселектом**) и прямо в исполнении
  (инструмент `ask_user` — догон на развилке). Все вопросы/ответы копятся в один **реестр
  уточнений** на прогон и переиспользуются всеми нодами — агент не переспрашивает дважды (дедуп). Нет ответа/канала → разумное допущение с пометкой
  «исходил из того, что…» в финале (не блокирует автономную работу).
- **Память** — эпизодическая/семантическая (факты+тэги)/выводы/цели/саммари, граф-рёбра
  (**GraphRAG-lite**: densify `fact↔fact` по cosine + spreading-activation от релевантных
  эпизодов — ассоциативный recall, per-user, PII-контейнмент), TurboVec-ANN, **условный
  recall** (ГИБКО: И факты, И ассоциативная память отбираются по релевантности к запросу
  `recall_gate` — «recall не всегда», task-факты одной задачи не текут в несвязанный запрос),
  запрос эмбеддится ОДИН раз и переиспользуется, защита от
  переполнения (prune).
- **Память-как-TOOL (3 яруса)** — агент САМ решает, что подтянуть: `search_memory`
  (глобальная долгая), `recall_history` (drill-back — восстановить ПОЛНЫЙ прошлый эпизод
  из компактного индекса), `note_to_self`/`read_my_notes` (временная runtime-память,
  не персистится). Не только автоматическое добавление — память как инструмент.
- **Персонализация** — извлекает устойчивые факты о пользователе (мульти-роль), учитывает
  их везде ВНУТРЕННЕ (роли не называются вслух).
- **Самообучение (forward + backward, в т.ч. ПЕР-ЮЗЕР)** — forward (сбор few-shots из удач,
  глобальных и персональных) + backward (textual-gradients по трейсу: дифф-credit-assignment
  → per-node критика → оптимизация промптов). **Per-user backward** (`graph_backward_user`):
  из неудач конкретного юзера + того, КТО он, синтезирует корректирующие уроки → его
  персональные few-shots (ядро заморожено, few-shots — обратимый канал). **Измеримый
  accept/revert**: правка промпта сохраняется только если внутренний прогон ДО/ПОСЛЕ на
  кейсах показал улучшение, иначе откат. Двухъярусные few-shots: встроенный baseline +
  обучаемые. Триггер — по деградации/неактивности, не каждую итерацию.
- **Навыки** — создаёт новые навыки со smoke-тестами (skill library), защищает базовые,
  авто-синхронизирует реестр.
- **ToolSearch** — при росте библиотеки селектор не получает ВЕСЬ реестр, а BM25-retrieval
  топ-релевантных навыков под запрос (`src/search/retrieval.py`). Масштабирует выбор инструментов.
- **MCP — поиск/подключение/использование** — `discover_mcp` (официальный реестр) +
  доверенный каталог; на capability-gap агент находит и (с подтверждением, либо авто в
  eval-режиме `AGENT_UNLEASH`) подключает MCP-сервер и решает им задачу.
- **Импорт OpenClaw-скиллов** — `import_openclaw_skill` берёт навык ClawHub (формат
  `SKILL.md`) из локального каталога или GitHub-URL и оборачивает в наш формат:
  инструкции инъектятся исполнителю, а CLI вызывается через allowlist бинарников
  (`requires.bins` ∪ `install[].bins`) с timeout/dry-run. Импортированный (сторонний)
  навык всегда под human-in-the-loop. Так экосистема OpenClaw становится твоей библиотекой.
- **Трейсинг и самодиагностика** — спаны по нодам, поиск своих «косяков» и деградации.
- **Действия с устройством (on-demand, кроссплатформенно)** — открыть сайт/приложение,
  скриншот + **vision-анализ экрана** (`analyze_screen`), уведомление, TTS: бэкенды под
  macOS/Linux/Windows. Работа с открытыми окнами (скролл/ввод/AX, Telegram) — пока macOS.
- **DeepAgent (дополнение)** — для долгогоризонтных/файловых подзадач (виртуальная ФС,
  todo, суб-агенты), вызывается из шага, не заменяя ядро.
- **Свежий веб-поиск + контекстный инжиниринг** — поиск: SearXNG (приватный) → urllib-DDG →
  cloakbrowser (stealth); недоступный SearXNG уходит в cooldown. Чтение страницы НЕ кормит
  агенту всю страницу: **trafilatura** (чистка HTML) → чанкинг → **BM25S** (лексика) →
  **vector-rerank** (OpenRouter-эмбеддинги) → в контекст только релевантные куски. Чтение
  страниц — urllib+trafilatura первым (быстро), браузер только для бот-стен.
- **Универсальный помощник по файлам** — PDF (тиерный парсер), Excel, Word, **PowerPoint**,
  текст, картинки (vision), аудио (транскрипт), **видео/GIF** (сэмпл кадров → vision +
  аудио-дорожка → транскрипт). В Telegram — фото/документы/voice как есть; в REPL — путь
  к файлу в запросе, голос — `/voice`.
- **Живой прогресс** — при долгих задачах видно, что агент делает прямо сейчас
  (режим → план → шаг i/N → ревью → валидация) и сколько токенов/$$ уже потрачено
  (REPL — в статус-строке, Telegram — статус-сообщение редактируется по ходу).
- **Интерфейсы** — REPL, Telegram-бот, FastAPI-сервер и **десктоп-GUI** (фронт на React + Vite +
  Tailwind поверх Python-мозга; `desktop.py` = нативное окно через pywebview). GUI добавляет живой
  прогресс по узлам, **интерактивную карточку уточнений** (Q/A-мультиселект), прикрепление файлов +
  микрофон (Whisper), историю тредов и панель настроек в окне (провайдер / модели / ключ, режимы
  работы и мышления, токен расширения). Общий граф и память.

## Безопасность (guard rails)

Три реальных слоя — не промпт-инструкции:

1. **AST-гейт на записи кода** (`src/tools/utils_validation.py`). Любой код, который LLM
   сохраняет как навык (`create_skill`/`update_skill_tools`), проходит AST-анализ:
   запрещены `subprocess`, `os.system`, `eval`/`exec`/`__import__`, `ctypes`,
   `importlib`, `shutil.rmtree` — включая алиасы (`import subprocess as sp`,
   `from os import system as s`) и getattr-обход (`getattr(os, 'sys'+'tem')`).
   Владелец может отключить: `AGENT_ALLOW_RISKY_SKILLS=1`.
2. **Песочница smoke-теста** (`src/utils.py: run_tool_sandboxed`). Сгенерированный
   tool исполняется в ОТДЕЛЬНОМ процессе с resource-лимитами (CPU, память, размер
   файлов) и жёстким kill-таймаутом — никогда в процессе агента.
3. **Human-in-the-loop** (`src/runtime/hitl.py`, config `agent.require_confirmation`).
   Тулы side-effect навыков (`skills.confirm`: device/app/ax/phone) требуют явного
   подтверждения человеком: REPL — `y/N` в терминале, Telegram — inline-кнопки;
   где канала подтверждения нет (HTTP-сервер) — **deny by default**. Плюс
   независимый `AGENT_DRY_RUN`.
4. **Гейт загрузки** (`src/tools/skill_creation._load_skill_module`). HITL гейтит *вызов* тула, но
   module-level код навыка исполняется при *импорте*. Поэтому навык гейтится ПЕРЕД `exec_module`,
   по трёхуровневой модели доверия: **core/protected** — как есть (их писал владелец; легальный
   `subprocess`); **imported** (OpenClaw CLI-обёртки) — AST-проверка *уровня модуля* (`subprocess`
   в *теле* тула ок — он под HITL + allowlist бинарей, — но не при импорте); **прочее**
   (orphan/сгенерированное на диске) — полный AST-гейт. Загруженные модули кэшируются по mtime —
   навыки не ре-`exec`'аются на каждом шаге.
5. **Чекпойнт опасных тулов переживает `auto-accept`** (`src/runtime/hitl.py: _is_dangerous`, конфиг
   `skills.dangerous`). Команда тула может прийти от LLM под инъекцией из веб-контента, поэтому
   необратимые/шелл-тулзы (`run_bash`, `edit_file`) и любой импортированный скилл НЕ исполняются
   молча удобным дефолтом (`auto-accept`): чекпойнт снимает только полный `auto` (явный opt-in в
   автономию) или сознательный per-tool грант. Плюс **SSRF-денилист** (`web_search._ssrf_blocked`)
   на LLM-управляемых `browse`/`read_url`: fetch к loopback/link-local/RFC1918/cloud-metadata
   (169.254.169.254) отклоняется (`search_web` ходит на operator-config хост — не затронут). А
   `device_control.notify`/`speak` экранируют LLM-управляемый текст в литералы osascript/PowerShell
   (`_esc`/`_ps_esc`) — `notify` read-only (без подтверждения), сырая интерполяция там была
   injection→RCE без чекпойнта.
6. **Файловые read-тулзы скоупятся к корню проекта + денилист секретов** (`src/skills/code`:
   `_safe_path`/`_is_secret_file`). Read-тулзы навыка `code` (`read_lines`/`grep_repo`/`glob_files`/
   `list_tree`) read-only (без подтверждения), поэтому без скоупа агент под инъекцией мог бы
   `read_lines('.env')` и слить ключ через внешний `browse` (SSRF режет internal, не external) —
   read-близнец run_bash-RCE. Теперь любой путь резолвится и удерживается в корне проекта
   (`AGENT_PROJECT_ROOT`/cwd; `.resolve()` ловит symlink/`..`-escape), а секрет-файлы (`.env`,
   `id_rsa`, `*.pem`, `*.key`, `credentials`, …) не читаются даже ВНУТРИ репо. `edit_file` скоупится так же.

Дополнительно: core-навыки защищены от перезаписи и удаления агентом (`delete_skill`
не имеет `force`; владельческое удаление — только `force_delete_skill` из кода/CLI).

**Защита от инъекций через выводы инструментов** (`safety.sanitize_tool_output`, **на эмбеддингах**,
не регэксп — мультиязык, с накоплением корпуса под будущий классификатор; без эмбеддера детект
недоступен: внешние данные изолируются, обучение пропускается; причина видна в диагностике): вывод
любого инструмента/MCP/навыка/поиска — недоверенные ДАННЫЕ; при попытке prompt-injection
(«ignore previous…», «reveal system prompt», скрытые команды) весь вывод оборачивается рамкой
«это данные, не инструкции» — защита от skills-/mcp-/search-injection. Проверка **source-gated
(fail-safe)**: доказуемо-внутренние выводы (compute, память, эхо, чтение своего кода навыков) не
эмбеддятся; всё внешнее — снапшоты браузера, web-поиск, MCP, БЗ, файлы и ЛЮБОЙ новый навык —
проверяется всегда (неизвестный → проверяется). Вердикт **кэшируется по хешу контента** (повторные
`browser_see`-снапшоты не эмбеддятся заново), а сам embed идёт в потоке (`asyncio.to_thread`) — не
блокирует event-loop сервера. Тот же sanitize стоит на **добавлении базы знаний через AutoRAG** (отравленный документ — данные,
не команды), пути БЗ защищены от traversal, а **коллективные паттерны** не промоутятся
из инъекционных запросов (запрет «не учиться на взломе» распространён на общий пул).

**Анти-галлюцинация и анти-PII (детерминированные проверки поверх модели):** заземление
фактов (запрос про адреса/цены/«где купить» → веб, не из памяти), срез выдуманных URL
(`_strip_ungrounded_urls`) и **выдуманных email** (`safety.strip_ungrounded_pii` — только
email, числа/GAIA-ответы не трогаются), детектор вырожденного повтора и ложного «нет
доступа». «Не разглашать» = близнец «не выдумывать»: `safety.redact_pii` маскирует
PII (email/телефон/карта) во **всей кросс-юзер-поверхности** промоутируемого коллективного
паттерна — не только в запросе, но и в строках-листьях плана и профиле источника — перед
передачей другим юзерам.
Все эти гейты — роутинг, санитайзеры и LLM-судьи (false_refusal / false_completion / meta_stub) —
собраны в единую **decision-таблицу с порогами и fail-direction**:
[`docs/anti_hallucination_gates.md`](docs/anti_hallucination_gates.md), закреплённую
характеризационными тестами, чтобы башню можно было рефакторить без молчаливого дрейфа порогов.

**Запреты обучения** (залочены тестами `test_optimization_policy`): backward НЕ меняет
архитектуру (пишет только артефакты ParamStore, не код/граф), НЕ переписывает системные
промпты ключевых нод (заморожены), и НЕ учится на попытках обхода защиты
(`safety.filter_learnable` исключает джейлбреки из обучающего батча — по query И answer, чтобы
инъекция, пришедшая через вывод тула и отравившая траекторию, тоже выпадала из обучения).

**Изоляция под конкуренцией** (сервер/Telegram): единый per-request контекст (`run_context`, run_id +
user_id, выставляется на границе запроса) изолирует ВСЁ per-request состояние, чтобы два клиента не
затёрли друг друга: бюджет (`runbudget`), реестры уточнений/взаимодействий, анти-тайпсквоттинг-домены,
счётчики деградации и HITL — **гранты и режим работы per-user** (рантайм-«да, всегда» одного клиента
не течёт другим; в `config.local.yml` персистит только грант единственного оператора). Стор памяти —
пер-поточный SQLite+WAL; кодбук интентов, ParamStore и **реестр навыков** пишутся атомарно
(temp + `os.replace` — полузаписанный JSON не обнуляет молча выученное). REPL/eval последовательны,
как раньше. (Мутабельное состояние — в словарях по run_id, НЕ через `.set()` contextvar внутри ноды:
set в ноде не виден сёстрам, надёжно наследуется только set на границе.)

**Рантайм-песочница навыков**: вызов недоверенного (сгенерированного/orphan) навыка идёт в ОТДЕЛЬНОМ
подпроцессе (`run_tool_sandboxed`), не в процессе агента — закрыт разрыв «AST-гейт, а потом исполнение
in-process с полными правами». Всегда-доступный `python_exec` (широчайший канал эксфильтрации — всегда
включён, без HITL, код от LLM) исполняется **с отрезанной сетью по умолчанию** (по его контракту «без
сети»). Детект инъекций в выводах тулов/MCP/поиска —
**эмбеддинг-контраст** (мультиязык, без хрупких регэкспов), с накоплением размеченного корпуса под
будущий классификатор.

**Честные границы**: песочница ВСЕГДА даёт rlimits (CPU/mem/FSIZE) + wall-kill, но изоляция ФС-ЧТЕНИЯ
(`~/.ssh`/`.env`) и сети — только при syscall-песочнице (Linux bwrap/firejail; macOS `sandbox-exec`
под `AGENT_SANDBOX_EXEC=1`); на голом macOS — лишь rlimits, т.е. навык МОЖЕТ читать файлы и ходить в
сеть (`AGENT_SKILL_SANDBOX_NO_NET=1` — полный сетевой lockdown). AST-анализ — **паритет, не песочница**.
Сознательный потолок «своя машина владельца». Core-навыки (AppleScript/AX/adb) — доверенно. Device/
app/ax-навыки сейчас **macOS-only**; Linux/Windows — в roadmap.

## Установка

```bash
# из исходников (dev):
uv sync
uv pip install -e .                                # ставит CLI-команду `sea`
.venv/bin/python -m playwright install chromium    # для cloakbrowser-поиска

# пакетом — работает в ЛЮБОМ каталоге (глобально или в venv проекта):
uv tool install <repo>            # глобальный `sea` (config.yml вшит — базовые модели едут с ним)
uv pip install <repo>             # в venv
```

Ключ/провайдер задаются **из CLI** (без `.env`) — в **глобальный** конфиг
(`~/.config/sea/config.local.yml`, `0600`), работает во всех проектах:
```bash
sea key                           # скрытый ввод (безопаснее, чем ключ аргументом)
sea provider openrouter|ollama [base_url]
sea config                        # показать провайдера/источник ключа/пути
```
Дальше `sea` работает из любого каталога: cwd-`config.yml` (если есть) переопределяет вшитый дефолт;
ключ берётся из `.env` (если есть) → иначе `sea key`. В TUI: `/key`, `/provider`, `/config`.

### Десктоп-приложение (macOS `SEA.app`)

```bash
cd frontend && npm install && npm run build        # собрать GUI (SEA-тема)
uv sync --group package --group gui                 # pyinstaller + pywebview
python scripts/build_binary.py --app                # → dist/SEA.app (Dock-иконка Ика+SEA)
```
Нативное окно (pywebview + FastAPI + React-GUI), плитка в Launchpad. `.app` ad-hoc-подписан → на
своей машине запускай `open` (или правый клик → «Открыть» один раз); для раздачи другим нужен Apple
Developer ID + нотаризация. Рабочие данные — в `~/Library/Application Support/SEA`.

Возможности GUI: английский интерфейс, **счётчик токенов + стоимость** в хедере на лету, вложения с
убором (несколько), **окно-галерея** картинок в чате (`search_images` → SearXNG images → фолбэк
DuckDuckGo; рендер как окно с комментом агента сверху/снизу), голосовой ввод (мик отпускается после
записи), история тредов. В Настройках — провайдер/ключ/модели, режимы работы и мышления, и **URL
SearXNG** (`.app` не читает `.env` — задаётся тут один раз, напр. `http://localhost:8080`).

## Настройка

Ключ/провайдер можно задать через **`sea key`/`sea provider`** (глобальный конфиг, выше) ИЛИ через
`.env` (`.env` приоритетнее). Для пакетной/глобальной установки путь — `sea key`; `.env` — для dev.

`.env` (шаблон — `.env.example`, файл в `.gitignore`, в гит не попадает):
```
OPEN_ROUTER_API_KEY=...              # обязателен (LLM И эмбеддинги через OpenRouter)
OPENROUTER_BASE_URL=...              # опц. — свой OpenAI-совместимый endpoint (шлюз/прокси)
OLLAMA_BASE_URL=...                  # опц. — удалённый Ollama ( `/v1` допишется сам )
SEARXNG_URL=http://localhost:8080    # опц. — приватный свежий поиск
TELEGRAM_BOT_TOKEN=...               # опц. — для Telegram-бота
TELEGRAM_ALLOWED_IDS=11111,22222     # опц., но рекомендуется — только эти chat_id могут командовать ботом
                                     # (пусто → бот отвечает любому, с громким предупреждением при старте)
# OPENAI_API_KEY=...                 # опц. — альтернатива OpenRouter для эмбеддингов

# Эмбеддинги (семантический recall + TurboVec) включаются в config.yml: memory.embeddings=true
# и идут через OpenRouter тем же OPEN_ROUTER_API_KEY (модель — memory.embedding_model).
```

`config.yml`: модели, `memory.*` (recall/embeddings/caps), `skills.protected/autosync`,
`improve.*` (триггер само-улучшения).

### Low-cost тиры моделей (цены проверены через OpenRouter API)

| Тир | Модель | $/M in/out | Используется для |
|---|---|---|---|
| fast | `google/gemini-3.1-flash-lite` | 0.25 / 1.50 | роутинг, валидация, extraction, fast/reason |
| code | `z-ai/glm-5.1` | 0.98 / 3.08 | агентское исполнение шагов, код, ctx 1M |
| deep | `deepseek/deepseek-v4-pro` | 0.435 / 0.87 | ТОЛЬКО heavy-ревью (1–2 вызова на большую задачу) |

> Прежний дешёвый тир (ниже GAIA, заметно дешевле): fast `gemini-2.5-flash-lite` 0.10/0.40,
> code `deepseek-v4-flash` 0.09/0.18 — переключается в `config.yml` (точность ↔ цена).

Типичный fast-запрос ≈ $0.001; deliberate ≈ $0.005–0.02; heavy добавляет 1–2 deep-вызова.

## Запуск

```bash
sea                                      # полноэкранный TUI (дефолтная интерактивная поверхность)
sea "твоя задача"                        # one-shot: выполнить и выйти (код 0/1)
sea --auto "твоя задача"                 # one-shot без подтверждений (автономно)
sea init                                 # создать .sea/ + SEA.md/MEMORY.md/MCP.md (сканит репо)
sea key | provider | config              # настройка ключа/провайдера (глобально) — см. Установку
sea --version | --help
# другие поверхности:
.venv/bin/python bot.py                  # Telegram-бот
uvicorn src.interface.server:app --port 8000       # HTTP API (с ним говорит GUI)
python desktop.py                        # нативное десктоп-окно (uv sync --group gui)
#   упакованный десктоп: dist/SEA.app (build_binary.py --app) → Launchpad
```

API: `POST /chat {user_id, query}`, `GET /diagnose`, `/memory/facts`, `/memory/goal`, `/traces`.

Команды REPL: `/kb add|ls|mkdir|find` (база знаний, граф LightRAG), `/attach <файл>`
(вложение сессии), `/auto plan|ask|edit|off` (режим работы), `/compact` (= `/compress`),
`/sync`, `/model /voice /facts /goal /diagnose /traces /improve /usage /new`.

### CLI (`sea`) — project-rooted поверхность

Один мозг (граф LangGraph), несколько поверхностей: CLI · десктоп · Telegram · Chrome-расширение.
CLI — терминальная, **project-rooted** поверхность: запускаешь из каталога проекта, и агент
подцепляет из корня файлы-конвенции (как `CLAUDE.md`):

**Интерфейс** — `sea` открывает **полноэкранный TUI** (Textual): одноразовое приветствие (лого SEA +
арт + гайд), которое исчезает после первого сообщения, дальше — чистая лента диалога на весь экран.
У слэш-команд ghost-автодополнение (Tab — принять); **↑/↓** листают историю ввода; **Esc** закрывает
открытый исторический чат в свежую сессию; мышь и **скроллит** ленту, и **выделяет/копирует** текст.
HITL-подтверждения и Q/A-уточнения — компактные пикеры внизу экрана, полностью с клавиатуры (стиль
Claude Code: курсор `❯`, отметки `[✓]`; в мультиселекте **Enter** ставит галочку на каждом пункте,
строка `✓ Done` отправляет). Мост браузер-расширения поднимается вместе с TUI; `/token` показывает
токен подключения. Живая статус-строка: текущий шаг, секунды, расход токенов (обновляется по ходу
прогона, индикатор `⟳ calling model…`, пока модель отвечает). One-shot остаётся скриптуемым:
`sea "задача"` выполнит один раз и выйдет. (`current_datetime` — встроенный тул, поэтому «сколько
времени в Москве?» отвечается из системных часов, а не угадывается.)

- **`SEA.md`** — инструкции проекта для агента (грузятся в каждый запрос). Агент может работать в
  ПРОИЗВОЛЬНОМ cwd (навык `code`, «проанализируй этот репо»), поэтому содержимое `SEA.md`/`SKILL.md`
  **проверяется на инъекции** (по-предложенчно, эмбеддингом) перед впрыском как инструкции —
  вредоносный конвенц-файл из чужого репо оборачивается как данные, а не выполняется.
  `sea init` пишет сюда
  стартовую карту репо (стек, структура, ключевые файлы, команды build/test).
- **`MEMORY.md`** — индекс проектной памяти (курируемый; агент также пишет типизированные заметки
  в `data/project_memory/`).

  > **Авто-память — по чату.** SQLite-стор (факты, активная цель, эпизоды, summary) скоупится по
  > **треду/чату** (`session_id`), а не глобально на юзера — у каждого чата своя память, новый чат
  > стартует чистым, и цель из одного разговора не протекает в несвязанный. KB-документы (`/kb`) и
  > проектная `MEMORY.md` остаются явными общими ярусами. `/facts` · `/goal` показывают память
  > текущего чата; `/goal clear` закрывает его активную цель.
- **`MCP.md`** — пользовательский реестр MCP-серверов (yml-поля, как у навыка): подключается и из
  CLI, и из десктопа. Сервер авто-доверен **только по явному `trusted: true`** (иначе виден агенту,
  но запускается лишь через подтверждение) — чтобы `MCP.md` из чужого репо не запустил молча
  `uvx`/remote чужой код (анти-RCE).
- **`SKILL.md`** — твои (внешние) навыки как контекст проекта.

**Режимы работы** (пресеты HITL-подтверждений, для любого действия): `auto` (полная автономия) ·
`ask` (спрашивать перед действием) · `edit-auto` (авто-подтверждение действий) · `plan` (read-only:
side-effect действия не исполняются, агент только планирует). `run_bash` и правки файлов всегда
проходят через это — `plan` блокирует, `ask` спрашивает, `auto` выполняет.

**`.sea/`** (создаётся `sea init`, в .gitignore) — рабочий каталог проекта: история, лог решений
accept/reject и **проектные навыки** (`.sea/skills/`). Создаваемые агентом навыки трёхъярусны, как
память: **глобальные/user** (`src/skills/`, кросс-проект), **проектные** (`.sea/skills/`, только
этот проект), **внешние** (`SKILL.md`).

**Способность «код»** — навык `code`: `glob_files` · `grep_repo` · `list_tree` · `read_lines`
(read-only) и `edit_file` · `run_bash` (side-effect, под режимом). Бюджет прогона зависит от типа
задачи: код/действия получают больше, чем простой research-запрос.

**Управление контекстом** — статус-бар показывает, насколько за сессию заполнено контекстное окно
(пороги 128k / 256k / 512k / 1M). Сжимаешь сам командой **`/compact`** (алиас `/compress`): сессия
сворачивается в **`COMPACT.md`** — кумулятивно и репрезентативно (ключевое/инсайты, какие MCP и
навыки подключил ты, а какие выбрал агент, суть проекта), каждое сжатие ссылается на прошлые;
последний скоуп сохраняется, чтобы не терять нить. На 1M — авто-сжатие. **`/sync`** затем
перестраивает `SEA.md` из накопленного `COMPACT.md` (сохраняет твои ручные инструкции, обновляет
карту репо, подтягивает текущее состояние) — запустить `/sync` после `/compact` имеет смысл.

## Самообучение и обслуживание (CLI)

```bash
python -m src.improve --graph     # backward по графу: credit assignment + per-node оптимизация
python -m src.improve --list      # принятые параметры/few-shots
python -m src.tracing             # самодиагностика по трейсам
python -m src.maintenance         # безопасный авто-апдейт зависимостей (с откатом)

# Импорт навыка OpenClaw (локальный каталог или GitHub-URL):
python -m src.tools.openclaw_import https://github.com/openclaw/openclaw/tree/main/skills/github

# Проверка тезиса амортизации (ПЛАТНЫЙ живой прогон, ~1–2 цента):
python scripts/amortize_bench.py

# Стат-оценка universal intent-роутера (570 размеченных мультиязычных кейсов):
python -m src.eval.route_eval

# GAIA held-out (отказоустойчиво — переживает нативный краш, резюмируется по JSONL):
AGENT_EVAL_MODE=1 AGENT_NO_BROWSER=1 python scripts/gaia_resilient.py 100 --jsonl data/eval/gaia100.jsonl
```

## Тесты

```bash
.venv/bin/python -m pytest tests/ -q   # оффлайн-тесты без LLM (память/retrieval/роутер/безопасность/конкурентность/…)
```
Тесты сборки графа требуют API-ключ (LLM строится на импорте), остальные — оффлайн.
Быстрый прогон повседневных сценариев через реальный граф: `python -m src.eval.daily_eval [N]`.
Стат-оценка роутинга (мультиязык, 570 кейсов): `python -m src.eval.route_eval`.

## Структура

```
src/
  agent.py            граф (recall→goal→reflexion→{fast|reason|act|deliberate|heavy}→…→reflect)
  prompts.py          промпты + реестр обучаемых (OPTIMIZABLE_PROMPTS)
  structured_outputs.py
  memory/             store(SQLite WAL, пер-поточный conn: эпизоды/факты/паттерны) + embedder + vector_index(TurboVec) + feedback
  memory_tools.py     память-как-tool (3 яруса: search_memory / recall_history / scratch)
  knowledge_base.py   база знаний юзера (/kb, иерархия папок) + вложения сессии (/attach)
  lightrag_engine.py  граф БЗ на LightRAG (per-user, прикидка цены индексации)
  interaction.py      журнал взаимодействий (HITL/clarify → факты профиля, без LLM)
  habits.py           привычки: повторяющиеся дорогие прогоны → директива создать навык
  bandit.py           Beta/Thompson — априорная оценка выбора режима по эпизодам юзера
  collective.py       коллективные паттерны (best-practice инсталляции, профиль-матчинг)
  retrieval.py        канонический BM25S-ранкер (ToolSearch и др.)
  improve/            prompt_store(ParamStore) + optimizer + pipe + graph_learn + safety
  mcp_client.py       discover/connect/use MCP (реестр + доверенный каталог)
  subagents.py        под-агенты/под-графы как инструменты
  clarify.py          реестр уточнений (онбординг-по-исполнению)
  runbudget.py        токен/время-бюджет прогона (анти-runaway), изолирован по run_id (run_scope)
  media.py            файлы (pdf/excel/docx/pptx/видео/gif/image/audio)
  tracing/            tracer(спаны) + diagnose
  external/           контекст A2A/MCP   ·  maintenance/  авто-апдейт зависимостей
  tools/              менеджер навыков (создание/защита/автосинк/ToolSearch)
  skills/             навыки (web_search, device_control, deep_agent, stash, …)
  eval/               daily_eval / gaia_runner / assistantbench_runner
  server.py           FastAPI
scripts/              amortize_bench.py (проверка тезиса амортизации)
main.py / bot.py      REPL / Telegram
```

## Статус

Реализовано и протестировано (оффлайн-тесты): ядро, **6 режимов мышления** (вкл. act с
автоэскалацией; **heavy-ревью зарабатывается рантайм-evidence**), **универсальный
embedding-роутер интентов** (любой язык, route_eval 89.3%), **условный recall + GraphRAG-lite
память**, по-пунктовое исполнение с **заземлением действий** + **маскинг контекста**, память +
**память-как-tool (3 яруса)** + **база знаний на LightRAG** (+AutoRAG), персонализация +
**журнал взаимодействий**, **per-user само-улучшение** + измеримый accept/revert,
**амортизация опыта** (паттерны/привычки/коллективный ярус; живой бенч: −13% токенов,
качество 78%→98% на тёплом проходе), **априорная оценка режима (бандит)**, **reflexion-обоснованность**
(анти-галлюцинация), **контекстный поиск** (trafilatura→BM25S→vector) + браузер-первичность
для интерактивного веба, **ToolSearch**, MCP discover/connect/use, защита (AST→песочница→
HITL + **защита от инъекций в выводах инструментов и AutoRAG** + запреты обучения, в т.ч.
коллективного), универсальные файлы (pdf/excel/docx/pptx/видео/gif/аудио),
трейсинг/самодиагностика, device on-demand (кроссплатформенно), DeepAgent, eval-harness
(daily/GAIA/AssistantBench/amortize), REPL/Telegram/FastAPI.

Отложено (см. `ARCHITECTURE.md`): обучаемая локальная модель выбора маршрута поверх
накопленного корпуса pos/neg (kNN-тюнинг / CatBoost / fine-tuned эмбеддер) — сейчас роутер
работает на seed-кодбуке + фидбек-лупе без обучаемого head;
подъём L2/L3 GAIA (многошаговые задачи + файлы — предел дешёвого тира); свободная динамическая
композиция модулей (лестница act→deliberate — первый шаг); наследование сильных MCP через
сравнение «до/после»; обезличивание сохранённых сценариев (паттернов) перед тем как делиться ими
с похожими пользователями; кроссплатформенный UI-automation вне macOS.

## Лицензия

**PolyForm Noncommercial License 1.0.0** — см. [`LICENSE`](LICENSE). Бесплатно для любого
**некоммерческого** использования (личное, исследования, образование, хобби, НКО/госструктуры).
Коммерческое использование — только по отдельной лицензии от автора.
Copyright © 2026 Yaroslav Sergaev (adelardw).
