# Design lock for the prospective part

This is a local design record, not an external preregistration. The earlier 1200
pruning tasks, the Qwen project results, and their distributions were inspected.
Use the earlier pruning tasks for training only. Do not select a configuration
using the new data. No new LLM requests. Count one task per valid distinct multiset.

Use all four procedures in `feedback_timing/pruning.py` in order bare, min,
changed, all. Count every emitted event, including initialization and tests.
A successful witness must pass the independent load check. Budget 128 per task.
Controller sees only answers to binary questions on public input, with each question
costing one event, separately test 0, 4 and 16. The fee is illustrative, not time.
A leaf must pick exactly one procedure. No parallel free probes or reuse of
counterfactual outcomes. Stop immediately on a solution. Count failed attempts too.
No attempt to estimate the cost of offline calibration, host CPU or model tokens.

Binary menu in stable order, with b bins, c capacity, w weights

1. b >= 6
2. b odd
3. c >= 26
4. minimum weight equals 1
5. maximum weight exceeds 3c/4
6. at least b weights equal 1 or 2
7. at least b distinct weights
8. at least two weights exceed c/2
9. sum of the b largest weights exceeds 3bc/5
10. some pair of distinct positions sums to c

Train by exact maximization of solved count, breaking ties by fewer total questions,
then first visited (leaves before queries, menu order, false subtree first).
The primary comparison is a depth ≤3 adaptive policy versus the best constant
chosen on training. Secondary comparisons against a single question, the best
fixed set of ≤3 questions with optimal decoder (empty training cell defaults
to the training constant), and a cost-blind depth ≤3 policy trained at zero fee.
Report all prices, train and test, per-task wins and losses and actual charged
work. Also compute retrospective bounds on test. No pooling of repeated comparisons.
Report a two-sided exact sign test on discordant pairs for the single primary
comparison only, under conditional exchangeability of paired signs. Interpret
cautiously given deterministic sampling, fixed size strata and deduplication.

Generate 2400 additional exact-fill tasks as in `pruning.fresh` with the same b,
c schedule, fresh seed `fh-budget-1/test/` followed by the decimal index starting
at 0. Exclude every multiset with equal capacity in the previous packing, timing
and pruning sets and all earlier samples in this run. As a secondary transfer
check, generate 1200 further tasks with seed prefix `fh-budget-1/shift/`,
the same b, c = 31 + i mod 11 and four positive pieces per bin using three cuts.
Exclude duplicates across all sets. Never refit on the second distribution.

The Qwen corrected comparison is descriptive replay only. Keep the 18 paired
starts and all three arms. Compare constant, domain, case, and full hindsight.
Use each repetition to choose a policy and evaluate on the other, both ways,
with deterministic ties solo, flat, adaptive. No generation or causal claims.
