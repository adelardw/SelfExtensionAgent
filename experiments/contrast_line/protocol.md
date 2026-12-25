# Single-line repair transfer study

This is a local plan. We inspected titles, sizes, eligibility counts and some
patches during design. We did not tune on any inference outcomes for this cohort.
The question is whether choosing roles before spawning a worker helps recover
a localized maintainer edit. We use the public SWE-bench Verified test split,
revision c104f840cc67f8b6eec6f759ebc8b2693d585d4a. This experiment supplies
the file and hunk location and gives no repository access. We report only
lexical agreement. Equivalent code can fail and memorization is possible.

Use all 53 retained single-file, single-hunk, one-for-one Python replacements
in design.py. Exclude literal replacement leaks in the issue, filtered topics,
unsupported or unchanged token sequences and oversized contexts. Input is
a cleaned prefix of the issue, path and original hunk, without the added line.
The old-line marker discloses localization. Each case runs on two fixed
OpenRouter endpoints. For each issue and endpoint, randomize collection order
with seed 827953. A trajectory has one slot, at most three calls, 160 output
tokens per call and a USD 0.0015 reservation. No generator tools, test oracle,
model training or paid judging. A global bound of USD 0.50 includes failures.
Use the same prompt and output format for all roles apart from the focus and
the owner's history. Freeze scripts and case hashes before launching.

* A. One owner sees its preceding proposals and can revise them.
* B. Three fresh workers use the first three predefined roles in order.
* C. Stop the B trace if its first two nonempty proposals match. The unobserved
  suffix cannot change the majority. This paired replay is exact for this rule
  and adds no independent samples. B pays for the third call even on agreement.
* D. The production optional selector chooses up to three roles from six with
  the same agreement stop as C. Completed siblings affect novelty and cost.
  The task adapter sends only role and problem to each worker. No nested
  delegation, tool development or memory between problems.

All arms choose the most frequent valid token sequence, breaking ties by first
occurrence. No valid sequence gives a miss. Ignore indentation, spacing and
comments. Keep string spelling and parentheses. No repair is executed. A and
D stop after two equal nonempty proposals. Empty or failed responses count as
attempts. Do not retry started jobs. Count interrupted jobs as failures and
reserve all three calls. Record actual metered tokens separately. Operational
aborts stop collection and cannot be scored as a completed study.

Primary contrast D minus C, averaging within issue over both endpoints.
Two-sided exact sign-flip tail under independent issue-level label exchangeability
at .05. Also report paired 95% percentile bootstrap intervals (10,000 resamples,
seed 827953), endpoint differences, counts of wins, ties and losses, an exact
repository-block sensitivity analysis and the exploratory D minus A comparison.
Call a result promising only with positive D minus C on each endpoint,
primary p below .05 and positive D minus A. No general efficacy claim.
