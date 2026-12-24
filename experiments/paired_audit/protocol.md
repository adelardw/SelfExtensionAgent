# Paired coverage audit · design lock

Question. Given two three-candidate portfolios with one identical candidate, how many distinct binary outcomes must one obtain to recover their signed success difference on each task? A candidate has one frozen potential outcome per task. The identity of the shared candidate includes its sample, context and checker. The audit may return a tie without knowing who passed. No distributional assumption is allowed in the stopping rule.

Design recorded locally before fetching the ten target reports or fitting policies. This is exploratory reuse of public data, without independent time stamping or prospective registration. One earlier SWE-agent report outside the cohorts was inspected to understand the schema. The internal pilot outcomes were already known.

## Inputs

Use the reported resolved set at `evaluation/verified/<id>/results/results.json` in [SWE-bench/experiments](https://github.com/SWE-bench/experiments). Compare two fixed five-column cohorts. In the directory listing available through 2025-06-30 take the last five lexicographic entries containing `_sweagent_` and separately the last five entries overall. The explicit lists below define the cohorts even if upstream changes.

### Same framework

- `20240620_sweagent_claude3.5sonnet`
- `20240728_sweagent_gpt4o`
- `20250225_sweagent_claude-3-7-sonnet`
- `20250511_sweagent_lm_32b`
- `20250522_sweagent_claude-4-sonnet-20250514`

### Mixed

- `20250616_Skywork-SWE-32B+TTS_Bo8`
- `20250623_warp`
- `20250627_agentless_MCTS-Refine-7B`
- `20250629_deepswerl_r2eagent`
- `20250629_deepswerl_r2eagent_tts`

A one means membership in the reported resolved set. Zero includes missing submissions and failures. Require a 500-ID universe with identical project keys across cohorts, checked against a complete external manifest or the union of submitted IDs when exactly 500 with complete report support. Fail closed on inconsistency. Report coverage and missing records. The two cohorts reuse the same tasks. Never pool them as independent observations. Run a separate diagnostic on all failed-root test cases of the frozen local pilot with the five follow-ups, grouped by task family. No new generation.

## Policies and estimands

For each cohort enumerate all 15 unordered partitions (1 common, 2 left-only, 2 right-only). Treat each comparison as a separate audit, without amortization across comparisons. Unit cost per unique label. Count every label inspected, with free local computation. All policies must recover the exact signed per-row gap for every possible completion. Stop at the first determined gap, skip irrelevant probes. Use lexicographic column tie breaking.

* Fit a decision tree by exact Bellman recursion on training rows with one extra count per possible 5-bit outcome. Fit the best fixed order over all 120 permutations with the same smoothing, stopping and skipping. Train separately leaving one whole repository or family out. Training sees no held-out labels or marginal rates.
* Primary contrast in each external cohort is the paired difference in total probes between those two policies. Report absolute totals, savings as a fraction of fixed probes, and per-repository totals including losses. Give each task equal weight. Also report the mean paired difference per comparison with equal project weights. No independence across folds, partitions or cohorts. No pooled significance tests.
* Controls include full enumeration, a common-first order, the outcome-aware minimum certificate, a hindsight best fixed order (one permutation per partition per held-out group) and a hindsight best decision tree fitted to the test histogram. The last three are bounds only. Report errors against full information. Zero errors is required.
* Report the internal pilot separately and preserve negative results. No claim about deployment savings, true patch correctness, prices, an improved model or an improved SWE-bench score. Any additional analyses must be marked exploratory.
