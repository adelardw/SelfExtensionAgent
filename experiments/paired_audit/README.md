# How many checks does a portfolio comparison need?

A research artifact for review. The [theory note](theory.md) derives an exact small-instance bound and general scaling arguments. The [design lock](protocol.md) describes the empirical comparison. The analyses of scaling, prior sensitivity and amortization were added after seeing the primary outcome. All numbers below count distinct **binary outcomes requested in a replay**. No agent ran SWE-bench for this study.

## Main finding

One common candidate and two private candidates per side make five possible checks. For each task the auditor must recover whether the left portfolio alone succeeds, the right alone succeeds, or they tie. A tie can be certified with a single common success. Simply stopping and skipping logically irrelevant checks accounts for most external savings. Fitting a more flexible decision tree gave no aggregate advantage over fitting a priority order on either external cohort.

| Replay | Tasks | Comparisons | All five | Common first | Fitted priority | Fitted tree | Tree saving vs priority |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWE-agent entries | 500 | 7,500 | 37,500 | 22,281 | 20,187 | 20,233 | −46 (−0.228%) |
| Mixed entries | 500 | 7,500 | 37,500 | 20,440 | 19,552 | 19,552 | 0 |
| Qwen3.5-9B follow-ups after root failure | 63 | 945 | 4,725 | 4,585 | 3,888 | 3,726 | 162 (4.167%) |

All verdicts agree with full information. There are 15 partitions per task and the two external cohorts have the same 500 tasks. Comparisons are heavily dependent. The empirical estimand is a finite replay total, without population-level inference. The tie in aggregate costs on mixed entries hides 50 cheaper and 44 more expensive comparisons. Equal-weighting projects gives −0.00249 and +0.00115 probes saved per comparison respectively. The pilot has only four rows with any follow-up success.

| External project | SWE-agent rows | Priority | Tree | Mixed priority | Mixed tree |
|---|---:|---:|---:|---:|---:|
| astropy/astropy | 22 | 1004 | 1004 | 1021 | 1011 |
| django/django | 231 | 8941 | 8963 | 8950 | 8949 |
| matplotlib/matplotlib | 34 | 1521 | 1543 | 1356 | 1355 |
| mwaskom/seaborn | 2 | 102 | 102 | 123 | 123 |
| pallets/flask | 1 | 22 | 22 | 18 | 18 |
| psf/requests | 8 | 277 | 275 | 312 | 312 |
| pydata/xarray | 22 | 773 | 771 | 722 | 722 |
| pylint-dev/pylint | 10 | 618 | 617 | 499 | 501 |
| pytest-dev/pytest | 19 | 742 | 744 | 626 | 627 |
| scikit-learn/scikit-learn | 32 | 1010 | 1007 | 964 | 962 |
| sphinx-doc/sphinx | 44 | 2030 | 2033 | 1911 | 1905 |
| sympy/sympy | 75 | 3147 | 3152 | 3050 | 3067 |

## An upper bound that depends on how often the portfolios disagree

In the five-bit model, the maximum reduction in expected checks from optimal priority to optimal adaptive order is 21.74% without restrictions. It falls to 17.24% when at least half the comparisons disagree, 8.20% at three quarters, and zero when all disagree. These are sharp mathematical bounds under a common distribution. The [conditional proofs](Theorem.lean) and [examples](theory.md#when-the-portfolios-disagree) were developed after the replay.

## Why the negative result is informative

* With test labels available to optimize a single policy per fold and partition, the best priority and best relevant-only tree cost 19,974 and 19,900 in the first cohort, 19,246 and 19,199 in the second. The empirical opportunities for additional savings under those conditions are only 0.37% and 0.24%. These are hindsight comparisons, not predicted savings. Per-input omniscient certificates would cost 17,370 and 16,617. Implementing those would generally require knowing the hidden answers.
* The sharp $23/18$ worst-case cost ratio applies to one five-bit partition under a common law. It does not imply that flexible trees beat priority orders after fitting. Neither system gets labels for free. Each development histogram is assumed available, so the acquisition cost for training a new system is excluded.
* [Exploratory sensitivity](sensitivity.json) shows that the pilot advantage becomes 18 probes without smoothing and zero with eight pseudo-observations per cell. The primary setting adds one per cell. It should not be used as evidence for deployment.
* [Exploratory reuse](sensitivity.py) requires all 15 answers on each task in one audit. A single trained priority order shares a transcript across partitions, stopping only when every gap is determined. Compared with acquiring all five labels once per issue, this uses **2,118/2,500 (15.28% saved)** and **2,057/2,500 (17.72% saved)**. The pilot uses 313/315. For a study that actually collects all pairwise comparisons this is the more relevant accounting. Neither estimate measures money, latency, or generation tokens.

## Data and methods

[Report IDs and Git object hashes](sources.json) identify ten scored entries and three disjoint reference reports from [SWE-bench experiments](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified). All three reference sets (generated union no_generation) agree on 500 issue IDs from 12 projects. The ten scores are reported resolved-set membership on that universe. Missing generations and missing logs are counted separately as reported in [histograms.json](histograms.json). A missing or unresolved issue has score zero unless explicitly listed as resolved. Raw patches and trajectories were never executed. These measurements inherit upstream reporting, test quality, possible contamination and missingness. See the [benchmark limitations](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/). A score here indicates recorded resolution only.

Each histogram has 32 counts indexed by bit mask, least significant bit first in the listed column order. The small-model replay uses the archived pilot's test rows with an unsuccessful root and five available follow-ups. No new provider requests. It is conditional on the original root and sample identities. It cannot simulate interventions that change a follow-up prompt or candidate.

[Audit implementation](audit.py) fits each partition on the sum of all other groups' histograms. For transcript $s$ compatible with weighted mass $M_s$, the optimal total cost is zero on a certificate and $M_s+\min_q[V(s,q=0)+V(s,q=1)]$ otherwise, over all relevant queries. This counts a probe once per compatible row without assuming independence. Enumeration fits the priority order against the same smoothed histogram. Common-first uses the remaining candidates in source order. The [results file](results.json) contains all group and partition totals. For masks `s-a-b`, `s` indicates the common candidate and `a,b` the disjoint private sets.

## Offline replication

Use CPython 3.13 (tested on 3.13.6) and preinstalled Lean 4.33.1 with Std. No model, Mathlib or external Python packages are required for verification. A toolchain manager may download a missing Lean version. Run in this directory or in the extracted ZIP.

```sh
python3 verify.py
```

The script copies only the allowlisted inputs to a fresh temporary directory. It verifies the local protocol digest, runs six differential tests, rebuilds the results, checks the integer certificates and recompiles the four Lean files. In the exported ZIP, `shasum -a 256 -c SHA256SUMS` also checks internal consistency. These are integrity checks without independent time stamping or source authentication.

* `python3 verify.py --export paired-audit.zip` creates a new archive after verification.
* `python3 extract.py /path/to/report-cache --download` separately rebuilds and compares histograms from pinned files. This optional step needs the repository checkout with the sibling `certified_portfolio/tasks.py` and `test.jsonl`. It fetches missing public reports from GitHub. With an existing cache omit `--download`. If an upstream file has changed, obtain the original Git blob using its ID in `sources.json`. The archive supports offline replication from histograms without source reacquisition.
* `python3 bounds.py --discover --emit` in a scratch copy reruns LP witness search using SciPy (tested with 1.17.1). Alternative feasible mixtures are possible. Ordinary verification reads the checked-in certificates and uses exact integer arithmetic.

## Scope of this artifact

The results describe a frozen, isolated, binary-label setting. A production harness has nonuniform costs, context changes, concurrent tools and stochastic verifiers. No production default was changed. The theoretical generalization, constructions and sensitivity analyses are exploratory. A high-priority independent test would randomize deployment of a precommitted priority order versus an adaptive auditor on new tasks, measuring paid tokens, total calls, wall time and exact agreement under replayable candidate identities.

AI assistance was used for design, analysis, proofs, code and writing. This package is for critical examination and replication. Human authors should independently establish the research contribution and verify originality, mathematical arguments and data rights before journal submission.
