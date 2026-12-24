# How far does first-success stopping transfer to repository repair?

An exploratory offline replay of archived SWE-bench Verified reports. No models, patches or benchmark tests were run. The available data do **not** establish a fixed-model comparison across harnesses. They allow us to isolate the role of access to the recorded verdict on a shared list of submissions.

## What can be selected without a verdict?

Each row below covers the **same 500 issues in 12 repositories**. The first list consists of five SWE-agent reports with different model identifiers. The second mixes five systems. The last uses only mixed columns 3 and 4, named `20250629_deepswerl_r2eagent` and `20250629_deepswerl_r2eagent_tts`. This exploratory pair shares a name stem. The archive establishes neither identical weights nor equal inference budgets. The three rows overlap.

| List | First entry only | First available | One verdict + fallback | All verdicts as needed | Any hit in hindsight |
|---|---:|---:|---:|---:|---:|
| SWE-agent | 333 | 333 | 363 | 373 | 373 |
| Mixed | 355 | 356 | 378 | 390 | 390 |
| R2E pair | 294 | 294 | 309 | 309 | 309 |

Counts are selected entries marked resolved. A missing first entry scores zero in column one. Column two skips entries marked `no_generation`. Both decisions use **zero current-issue verdicts**. Only the first is feasible without observing even the availability flag. The second requires a reliable runtime equivalent of that flag. Its gains over simply taking the first entry are 0, 1 and 0. No deployment was tested.

For a budget of b verdicts, scan in order, skipping missing generations. Submit the first reported success. After b failures submit the next available output **unchecked**, or abstain on exhaustion. For b = 1 the counts of confirmed successes / unresolved submissions / abstentions are 333 / 137 / 0, 356 / 121 / 1 and 294 / 166 / 25. The extra resolved submissions in the table come from unchecked backups. A controller required to certify every submission would abstain instead of making an unchecked choice. Full access eliminates unresolved submissions by construction, with 127, 110 and 191 abstentions. The [full curves](results.json) separate resolved, confirmed, wrong (submitted but uncredited) and abstained cases at every budget.

The final column is the post hoc union. With perfect sequential verdicts every order reaches that ceiling by stopping at the first positive bit or exhausting the list. This identity does not supply a verifier. In particular, the same archived bit drives stopping and defines success. No independent panel, hidden audit, false-accept estimate, or evidence of semantic correctness is available here.

## How much work does order save with perfect verdicts?

| List | Exhaustive visits | Source order | Uniform mean | Marginal rank | Greedy coverage | Greedy verdict reads |
|---|---:|---:|---:|---:|---:|---:|
| SWE-agent | 2,500 | 1,474 | 1,269.3 | 1,064 | 1,070 | 1,048 |
| Mixed | 2,500 | 1,135 | 1,200.6 | 1,000 | 991 | 963 |
| R2E pair | 1,000 | 789 | 747.5 | 706 | 706 | 678 |

A visit counts a report slot, including a missing generation. A verdict read counts a visited slot after skipping missing generations. All columns except exhaustive stop at the first success. Uniform means average over all 120 or two orders exactly. Greedy saves 199.3 and 209.6 visits relative to random order on the five-entry lists. Weighting projects equally gives 0.431 and 0.449 fewer visits per issue. Relative to simple marginal ranking, greedy costs six extra visits on one list and saves nine on the other. The large difference from exhaustive inspection primarily reflects stopping itself. Report slots vary in internal effort. These figures measure neither tokens nor execution time nor money.

## Design and verification

For each held-out repository, fit one order on the other eleven. Greedy repeatedly selects the entry resolving most training issues still uncovered, breaking ties in manifest order. Marginal ranking uses total training resolutions with the same tie rule. The first table uses greedy throughout. No held-out labels enter fitting. The first two ranks in all folds are 4,2 for SWE-agent and 1,4 for mixed (zero-based). This is retrospective work with previously studied cohorts and free historical labels. No preregistration or inference to a population of new repositories is intended.

The [source manifest](../paired_audit/sources.json) identifies public report Git blobs. The [joint counts](../feedback_timing/inputs.json) give repository, resolution mask, missing-generation mask and frequency. The script checks every projected mask frequency against [the earlier histograms](../paired_audit/histograms.json), plus column identities, missing and resolved totals, disjointness and sample sizes. Both archives derive from the same upstream reports. Raw report JSON was unavailable for independent re-extraction. Issue IDs and cross-list pairings cannot be recovered from these counts. Entries outside the resolved set score zero, including any uncredited missing logs. Lack of a missing-generation flag does not guarantee a usable patch. Reporting errors, benchmark contamination, unequal budgets and missingness remain possible.

Run in this directory with Python 3.10+ and the three sibling JSON inputs in place.

```sh
python3 -B replay.py
python3 -B -m unittest -q
```

The first command recomputes all folds and verifies the saved file including input SHA-256 digests. Use `--write` to regenerate it. Tests include all 243 ternary lists of length five at six budgets, a held-out label perturbation and aggregate checks. The implementation charges each queried bit and checks that one more permitted verdict converts the previous budget's selected successes into confirmed successes. No network access or external packages are required.
