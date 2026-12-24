# What changed after a failed program?

[Full paper](paper.pdf) · [Local protocols and offline verification](README.md) · [Source](paper.tex)

## Study I · Does the gain transfer to Exercism?

[Design](../contrast_fork/protocol.md) · [Screening and scope](../contrast_fork/README.md) · [Assignment ledger](../contrast_fork/assignments.csv) · [Exact comparison](../contrast_fork/report.json) · [Repetition and sensitivity](../contrast_fork/sensitivity.json)

The adaptive policy delivered **31/140 strict repairs** against **19/140** for the owner. The raw difference is 8.57 percentage points. The primary comparison averages paired differences within each exercise, then gives the 50 exercises equal weight. It yields **+10.50 pp**, a descriptive 95% exercise bootstrap interval of **[+3.00, +19.00] pp** and a two-sided exact sign-flip p of **0.015625**. Ten exercises improved, two deteriorated and 38 tied. The gain was +10.23 pp on Ministral, +5.77 pp on Qwen, +11 pp in the first round and +10 pp in the second. These are directions of change, with no separate significance claim per endpoint. The primary criterion was met on this cohort.

| Arm | Live | Strict | 3B / 9B strict | Rounds 1 / 2 | Attempts | Tokens | Recorded USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Owner | 26 | 19 | 8 / 11 | 9 / 10 | 311 | 1,266,653 | 0.10844 |
| B · Serial roles with transcript | 42 | 33 | 19 / 14 | 20 / 13 | 531 | 1,498,320 | 0.11137 |
| C · Separate roles | 44 | 33 | 17 / 16 | 16 / 17 | 550 | 1,517,542 | 0.10834 |
| D · Sibling cards | 35 | 26 | 13 / 13 | 16 / 10 | 572 | 1,556,262 | 0.11614 |
| E · Parent cards and nesting | 43 | 33 | 17 / 16 | 15 / 18 | 530 | 1,457,519 | 0.10710 |
| F · Local adaptation | 39 | 31 | 17 / 14 | 16 / 15 | 567 | 1,540,139 | 0.11258 |

The arm names are specific to study I. Each row covers 70 rejected programs twice, with 88 Ministral and 52 Qwen assignments. The adaptive arm used 21.6% more recorded tokens and 82.3% more recorded attempts than A. Both received the same ceilings. Counts include local preflight admissions. Recorded usage excludes shared generation and unknown charges on interruptions.

**Simpler alternatives remained competitive.** No component contrast passed its Holm adjustment. C minus B was −0.5 pp, D minus C −6.0 pp, E minus D +5.5 pp and F minus E −0.5 pp. Adjusted p values were 1, .15625, .328125 and 1. D minus C had unadjusted p = .039. Its round estimates were 0 and −12 pp. B attempted a bounded transcript in 111 runs. D, E and F packed sibling cards in 88, 89 and 88 runs. Only eight E and nine F trajectories reached depth two. None reached depth three. Counting 135 evolution decision events at the trajectory level in F does not show whether any plan was improved by that mechanism.

**Where the additional successes appeared.** An isolated audit rechecked 1,521 distinct exercise–source pairs. F had a passing revision in 36 trajectories, A in 22. Five of those opportunities in F and three in A were missed. The difference in availability (+14) minus the difference in missed hits (+2) equals the raw gain (+12). Among 138 matched pairs with both records complete, F alone solved 14. In 13 of these the owner had no passing archived revision. In the two owner-only successes F had no passing revision either. A different final selector cannot rescue a missing candidate on the same trace. A policy that writes new programs can change that trace. See the [decomposition](availability.json) and [Lean proof](Delivery.lean).

**Interruptions and stability.** The [operational amendment](../contrast_fork/README.md#recorded-interruption) retained five interrupted slots as failures. Sixteen runs recorded HTTP 429. Allowing all 21 affected outcomes to vary arbitrarily while holding other outcomes fixed yields an F minus A range of +8.5 to +15 pp. This post hoc bound does not establish significance for every reassignment. Across 70 states F solved 12 twice and seven once. The owner solved eight twice and three once. The exercise-weighted comparison uses both rounds.

Study I uses a different policy and a new corpus. It provides evidence for delegating under these limits. It cannot establish the value of all components, cross-project learning, an advantage at identical realized token cost or a win on repositories.

## Earlier tests of a cancellable pair

After an executable failure, giving a first worker a second, cancellable partner improved the number of submitted repairs on two problem sets compared with the owner alone. The comparison changes worker access, response schemas, history, activation and the optional message path together. On the first set this contrast was exploratory. On the second set it was the sole planned comparison. The requirement for positive change on **each** model and corpus failed because six HumanEval+ states produced a tie.

| Cohort | Owner only | Cancellable pair with sibling diagnostics | Difference | Attempts | Tokens |
|---|---:|---:|---:|---:|---:|
| [F](../contrast_admission/report.json) | 46/143 | 59/143 | +9.09 pp | 309 → 490 | 993,484 → 938,435 |
| [G](../contrast_followup/report.json) | 24/67 | 35/67 | +16.42 pp | 129 → 203 | 434,054 → 400,939 |
| [H](../contrast_capacity/report.json), same states as G | 28/67 | 36/67 | +11.94 pp | 139 → 201 | 507,303 → 415,020 |

The outcomes require a completed trajectory, a live public pass, a submitted program passing fresh public and withheld evaluations, and all per-run limits. The denominator includes abstentions and provider failures. Each problem can contribute one or two states, one for each eligible endpoint. A task-level sign test and whole-problem bootstrap avoid counting the two endpoints as independent problems. Each run has one model and one inference slot. All post-seed requests are fresh except for the explicit shared responses in E.

**Replication in G.** Across 53 problems, the combined policy won 14, lost 3 and tied 36. The two-sided sign test gives p = 0.01273. The descriptive 95% resampling range for the state-weighted difference is +5.63 to +27.94 pp. This is a separate estimand from the sign test. The problems occurred earlier in selection trials A–C. None had previously entered repair comparisons D–F. No repair was chosen using a held-out result.

| Stratum within G | Single | Relay | Problem wins / losses | Interpretation |
|---|---:|---:|---:|---|
| Ministral 3B | 13/45 | 22/45 | 11 / 2 | Largest observed change |
| Qwen 9B | 11/22 | 13/22 | 3 / 1 | Only four discordant pairs |
| MBPP+ | 20/61 | 31/61 | 13 / 2 | All 11 net additional successes |
| HumanEval+ | 4/6 | 4/6 | 1 / 1 | No net change |

The row groups overlap. Do not sum them. Fresh sampling, provider differences and different populations of failures preclude a claim about parameter count. In G, the owner used fewer requests, but paid more per request on average. Its median duration was 6.18 seconds versus 6.50 for Relay, which used 7.63% fewer tokens.

## Why this cannot be attributed to the channel alone

1. **Admission.** In [D](../contrast_repair/report.json), the owner passed 45/120, workers with optional diagnostics masked passed 59/120 and workers with optional diagnostics enabled passed 53/120. The 179 packed messages all came from a parent. No sibling diagnostic was packed. Granting permission alone did not expose a worker to evidence.
2. **Content.** [E](../contrast_peer/report.json) triggered one extra request in 143 of 546 states. A routed failure example rescued 31 failures. A fresh request rescued 28 and a static example rescued 25. The first 369 strict successes were shared. Neither the six-hit advantage over a static example nor the three-hit advantage over a fresh request survived the planned comparisons.
3. **Policy.** In F, the default action recommended a singleton in 143 out of 143 first worker decisions even with an affordable, positive-scoring pair. Admitting the pair with cancellation changed the outcome from 54 to 55 strict successes without messages. Enabling sibling evidence yielded 59, a further four. This last comparison produced 11 wins, 7 losses and 125 ties. The range was −2.90 to +8.45 pp, Holm-adjusted p = 0.961.
4. **Delivery.** In F, 116 sibling records reached prompts in 104 trajectories. In 80, a recipient produced a checked preview. Fifteen had a publicly passing preview, thirteen had a strictly passing preview and thirteen delivered that exact code. Twelve of these thirteen had an equally successful no-message counterpart. Matching text alone cannot establish that the message helped.

The 143 first-worker prompts in F were pairwise identical across Deferred and Relay. Independent calls produced eleven different first-wave cancellation decisions before the second worker could receive a message. The two policies therefore compare different stochastic trajectories. A difference among recipients would select on events that happened after assignment.

## Why vary response capacity?

In G, 9 of 14 Relay-only successes coincided with the owner reaching an output limit. The limit was 1,500 tokens per request. To test the sensitivity of the comparison we repeated **every** G state with a 3,000-token ceiling in [H](../contrast_capacity/report.json). Six requests, 32,000 aggregate tokens, USD 0.005 and 105 seconds remained the same in both arms. The controller's reasoning policy also reads this ceiling. Changing it can affect more than truncation.

Single went from 24 to 28 strict deliveries. Relay went from 35 to 36. Truncation dropped from 27 to 16 runs for Single and from 16 to 10 for Relay. The wider-ceiling comparison had 14 problem wins, 6 losses and 33 ties (p = 0.1153). The change in the gap was −4.48 pp, with a paired resampling range of −20.59 to +10.61 pp. Both endpoints and both corpora favored Relay in H. The test did not meet its threshold. Repeating the same problems does not double the sample size.

**How much does this matter across the whole stream?** Keeping the 369 strict first answers in E and applying each F policy to the 143 triggered states would give 415/546 for Single and 428/546 for Relay. That difference is +2.38 pp across the original stream, compared with +9.09 pp after conditioning on failure. This is a retrospective composition of two observed stages. It assumes E's gate and an additional allowance only for eligible failures.

## Evidence boundaries

The only role of the replay of 500 [archived repository issues](../contrast_transfer/README.md) is to evaluate stopping given recorded verdicts. There were no new SWE-bench submissions. There is no independent project-scale comparator in these data. Interventions on admission live in the experimental runners. The production default is unchanged. The paper does not establish a general advantage across domains, verification of arbitrary programs or autonomous long-term self-improvement.

The primary outcomes and protocols are local records, without a public preregistration timestamp. F's 30-test sensitivity family and the trace analysis are post hoc. D, F, G, H and I are repair trajectories from common failures. A–C and E have different denominators. The results cannot be combined into a single benchmark solve rate.

## Verification

Run `python3 -S experiments/contrast/check.py` in the working tree or the unpacked review archive. It checks hashes and replays all analyses using the Python standard library. Regrading untrusted submissions requires the isolated repository environment and pinned datasets. See [reproduction notes](README.md).

Across A–H the local receipts account for 5,689 attempt admissions, 8,657,222 recorded tokens and approximately USD 0.698 in model usage, including controls and estimates. Three admissions stopped before a request was packed. Missing and estimated provider records make this a usage estimate, not an invoice. In A–C and E identical controls and shared first calls are counted once. The 1,200 full-loop runs are D (360), F (572), G (134) and H (134). Additional candidate grading uses separate isolated processes. By trial the grader checked 538, 1,052, 275 and 307 distinct problem–source pairs, respectively. A program that appeared in more than one trial was checked in each.

Study I adds 840 assigned trajectories, 3,203 recorded attempts including screening, 8,969,409 tokens and USD 0.676244225 in recorded usage. The conservative debit is USD 0.782490455 with uncertain reservations included. Across A–I the corresponding totals are 8,892 attempts, 17,626,631 tokens and approximately USD 1.374 in recorded usage. The [archive audit](availability.json) partitions 2,040 assignments into 669 strict hits, 35 missed hits, 1,331 complete records without a passing revision and five interrupted assignments. These are bookkeeping totals across different protocols and repeated problems.
