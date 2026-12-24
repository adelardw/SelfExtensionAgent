# When should a supervisor intervene?

An exploratory research extension of Foundational Harness. The central distinction is between **choosing among fixed continuations** and **sending a checked fact that changes the search**. A third mechanism, sending new text that changes the distribution of an LLM's next proposal, still needs a prospective experiment. No production settings, API requests or model weights were changed.

## 1. Timing and the value of feedback

Consider a fixed initial observation, a fixed random tape, a pool of frozen actions and a trusted verifier. Stop on the first pass. If the controller learns only pass or fail, each nonterminal step has a single possible observation. Following the all-failure path gives a fixed order that returns exactly the same first success. This is a pointwise equivalence. A controller that also sees the failed program, execution time, a counterexample or a repository diff has a different information set.

Suppose a supervisor may deliver one bit at each of $m$ predetermined checkpoints. Between checkpoints the system may try at most $k_0,\dots,k_m$ candidates. The total number of candidate slots in the complete decision tree is

$$C=\sum_{j=0}^m 2^j k_j.$$

For a pool where any candidate may occupy any slot, the largest possible success count with a clairvoyant supervisor equals the best union coverage of at most $C$ candidates. Every path uses at most $\sum k_j$ attempts. The upper bound follows by flattening the tree. For attainability, place the chosen candidates in preorder and let an oracle send the path to any hit. Earlier success on the same path also suffices. For a required prefix, keep its candidates fixed and optimize the remaining slots on prefix failures. A real observer cannot read unexecuted outcomes. This limit assumes a fixed schedule, costless signals and no timing channel. Budgets denote upper limits, so empty slots are allowed.

For example, with three total attempts, a bit after the first rejection allows up to five slots. After the second it allows four. A later signal may still be more useful if its predictions are more accurate. Slot count alone does not determine success.

For two actions $A,B$ and an observed bit $s$, let $a_s,b_s$ count tasks in group $s$ that only $A$ or only $B$ solves. Relative to the best fixed choice, the best mapping of the bit to the action improves the solved count by

$$\sum_s \max(a_s,b_s)-\max(\sum_s a_s,\sum_s b_s).$$

This is strictly positive exactly when the two strata have opposite strict preferences. An actual policy compared with a fixed baseline must rescue more tasks than it loses, plus the observer's cost expressed in units of task reward. These statements concern paired outcomes in one population. Fitting a policy on another population may reverse the sign. Always compare at the same initial information and account for all resources, including acquiring feedback.

[Timing.lean](Timing.lean) checks `binary_only`, `union_cap`, `path_cap`, `oracle_exact`, `earlier_bit`, `switch_iff` and `break_even` with Lean 4 and Std. The formal theorem compares candidate lists and reachable paths on every Boolean hit function. The population optimization and randomized-policy interpretation use the arguments above. The theorem does not prove that a trained router can produce the oracle's message.

## 2. What one bit achieved on recorded agents

[Protocol](protocol.md) · [Frozen replay inputs](inputs.json) · [Per-project results](results.json)

Each external system takes a turn as the first worker. On its failure choose one backup. The bit indicates inclusion in the source report's `no_generation` set. A positive answer is membership in the recorded resolved set. One backup per failure makes call counts equal for both policies for a given root. Fit on all other projects. The ten conditions share tasks and must not be treated as independent samples. Columns use the order in [the pinned source manifest](../paired_audit/sources.json), zero based. All recovery counts below exclude initial successes.

| Cohort / first | Initial successes | Flagged failures | Fixed recoveries | Learned bit | Best observed bit in hindsight | Oracle bit | Any backup |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed / 0 | 235 | 0 | 133 | 133 | 133 | 148 | 155 |
| mixed / 1 | 355 | 3 | 23 | 23 | 23 | 31 | 35 |
| mixed / 2 | 116 | 39 | 253 | 253 | 253 | 270 | 274 |
| mixed / 3 | 211 | 45 | 155 | 155 | 155 | 169 | 179 |
| mixed / 4 | 294 | 3 | 84 | 84 | 84 | 92 | 96 |
| same / 0 | 168 | 11 | 180 | 180 | 180 | 200 | 205 |
| same / 1 | 116 | 50 | 226 | 224 | 228 | 251 | 257 |
| same / 2 | 312 | 2 | 51 | 51 | 51 | 56 | 61 |
| same / 3 | 201 | 4 | 148 | 148 | 148 | 167 | 172 |
| same / 4 | 333 | 0 | 30 | 30 | 30 | 35 | 40 |

In the only non-tie, the learned rule lost two cases in the held-out Django project and gained none. In that condition, an omniscient bit could rescue 25 more cases than the best single backup. Even when fitted on the evaluation data, the actual field recovered only two extra cases. Capacity and the usefulness of a specific signal are different. The assumed availability of that field at decision time should be validated in a real system. Source reports are from [SWE-bench experiments](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified). They carry [known measurement limitations](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/). This is an offline replay.

On the archived Qwen3.5-9B pilot, the first answer solved 9/72. The fixed and bit-conditioned choices learned from the separate 24-task development set both chose repeat2 and solved 11/72 at 20,241 tokens. The best single backup in hindsight solved 12/72 at 20,243 tokens. A post hoc rule sending malformed shapes to construct and other failures to repeat1 reached 13/72 at 20,660 tokens. All used 135 logged calls. Only four failed-root cases had any successful continuation. These data cannot estimate the benefit of this rule on new inputs.

## 3. New deterministic experiments

Each study has a locally hashed design, without external registration. The weights come from feasible integer exact-fill tasks generated by cutting capacities into triples. Splits exclude duplicate multisets at equal capacity, including against the older pilot. This is one synthetic distribution, with no neural inference.

**Continue or restart.** [Protocol](search_protocol.md) · [Outcomes](search.json). On 400 development tasks, the best threshold policy chose to keep the current search for every value of the skipped-symmetry count. On the 1,200 evaluation tasks the result was 821 successes. Switching to input order after 32 probes yielded 236, including 180 solved before the checkpoint. Perfect foresight over the two continuations could reach 831. The other checkpoints at 16 and 64 gave oracle ceilings of 832 and 828. There is little headroom for a better classifier in this pair. The constant rule makes the paired test degenerate.

**Change the search.** [Protocol](pruning_protocol.md) · [Outcomes and per-task labels](pruning.json). Use another 1,200 fresh tasks. Branches place weights in descending order, avoiding duplicate residual capacities at a level. At an intermediate node each bin must be filled exactly from a subset of the remaining items. The possible sums are encoded as a bit mask, computed backwards using $S_i=S_{i+1}\lor(S_{i+1}\ll w_i)$ and $S_n=1$. A missing bit rejects a branch. A present bit never proves feasibility. This is an application of an established constraint-programming idea. See [A Constraint for Bin Packing](https://www.dcs.gla.ac.uk/~pat/cpM/papers/shawBinPack.pdf).

| Strategy | 128 prefix probes | 128 units including checks | Wins / losses vs bare under inclusive accounting |
|---|---:|---:|---:|
| Continue without extra feedback | 846 | 846 | 0 / 0 |
| Restart after 32 | 211 | 211 | See oracle comparison below |
| Best outcome of these two per task | 861 | 861 | 15 / 0 |
| Minimum remaining weight | 966 | 916 | 107 / 37 |
| Subset sums for the changed bin | 1,015 | 930 | 144 / 60 |
| Subset sums for every bin (primary) | 1,016 | 396 | 47 / 497 |

The primary all-bin treatment gained 170 tasks under prefix-only measurement. Against the 861-task frozen union, it gained 155 with zero losses. Once check costs enter the cap, this treatment collapses. The changed-bin ablation was the best of these checked variants under that accounting. It recovered 130 outside the union but lost 61 that the union could solve, a net gain of 69. This ranking was observed after evaluation. It needs replication on an independent distribution.

The inclusive ledger charges an item of suffix preprocessing, one attempted nonempty assignment, or a single residual lookup one unit each. Both solver arms stop on a checked witness. Sorting, symmetric labels skipped, final validation, and controller CPU are outside this metric. Counts of scanned labels are reported separately. Equal unit prices are illustrative. No dollar, wall-time, throughput or token advantage follows from this ledger.

With $n$ items and $b$ bins an all-bin successful path requires at least $2n+(n-1)b$ inclusive units, even with no backtracking. At six bins and 18 items this is 138. At seven bins and 21 items it is 182. Both exceed 128. [Pruning.lean](Pruning.lean) checks the conditional path lower bound, a necessary bitset condition, sound rejection and equivalence of guarded and unguarded existence for unrestricted exact fill. It does not formalize Python, elapsed time, the generator or preservation of success within a metered budget.

## 4. Interpretation for the harness

Before enabling an observer, measure four quantities on paired traces with identical candidate identities and verifier versions.

1. Can the cheapest successful trajectory fit the remaining budget with this observer enabled? Rule out configurations only with a valid lower bound.
2. How much can even perfect selection among existing continuations recover? Small headroom suggests changing the candidates, tools or search procedure.
3. How much of that headroom is accessible from fields available at the checkpoint? Give the router only data that can change its decision. Keep untrusted tool output separate from instructions.
4. Does the trained policy still beat the fixed baseline after all intervention costs and losses on new projects? Keep the default unchanged until that comparison succeeds.

The distinction between oracle opportunity and observed signals overlaps with [routing diagnostics](https://arxiv.org/abs/2608.08265). [VeriHarness](https://arxiv.org/abs/2607.14167) studies structured feedback for repair. [SPLIT](https://arxiv.org/abs/2610.23255) examines allocation under imperfect verification. The results here concern a trusted verifier and first success, which differs from the earlier paired audit's signed comparison. The timing identity and the two-action criterion are elementary. No priority claim or general performance claim follows.

**Next discriminating experiment.** Precommit to a held-out set of software tasks with deterministic public validators and separate hidden acceptance tests. From a common failed checkpoint randomize whether the router sees a structured failure class and whether the worker sees a verified failing example, as a two-by-two factorial. Include fixed retry and direct tool-only baselines. Hold available actions and maximum charged cost constant, report realized costs and false acceptances, cluster by repository, and count calibration overhead. Reuse an outcome only if model, sample, full input, environment and checker are identical. A changed prompt requires a fresh call. This experiment has not been run.

## Reproduction

Use CPython 3.13 and the local Lean 4.33.1 toolchain with Std. From this directory, `python3 verify.py` replays the saved data in a clean temporary directory and rebuilds the two proofs. `python3 verify.py --export feedback.zip` writes a new deterministic supplement after verification. No cloud requests or third-party Python packages are needed for offline checks. The Lean toolchain must already be installed for offline use.

For optional source reacquisition in the original repository, use the public report cache from `../paired_audit/extract.py` and run `python3 prepare.py /path/to/cache`. The 13 Git blobs and pilot file hashes are checked. The standalone supplement contains aggregate public masks, sanitized pilot verdicts with usage, and the earlier packing inputs required for duplicate rejection. No raw model responses or credentials are needed. Protocol digests check consistency only. The research design, analysis, text, code and formalization received AI assistance. Independent human review and a rights check remain necessary before distribution.
