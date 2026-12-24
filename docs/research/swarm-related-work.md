# Related work on communication, delegation and verification under a shared budget

A useful diagnostic can improve a failed draft even when starting over would have worked just as well. This distinction motivates two questions for [Swarm](../adr/0007-foundational-swarm.md). Given a particular state, does an intervention help? Given the original task and a fixed budget, should a controller spend resources reaching that state and intervening? The studies below differ in which question they answer. We treat arXiv results as reports from the linked versions, with the specific models, budgets and outcomes indicated.

## What does communication add to independent search?

[Debate or Vote (2025)](https://arxiv.org/abs/2508.17536v2) separates the vote over initial answers from the subsequent exchange of arguments. Across seven NLP benchmarks, voting alone accounted for much of the observed gain. The paper's mathematical result depends on its belief update model. A recipient who can execute a peer's proposed counterexample has access to a different source of evidence. A useful control preserves the initial answers and the aggregation rule while varying access to the message.

A stronger positive case comes from [Scaling Discovery through Test-Time Communication (2026), Figures 3–4](https://arxiv.org/html/2609.21032v1). Agents could share discoveries through a directory while playing ARC-AGI-3 games. Independent attempts led early in the output-token comparison. At higher expenditure, teams of three and five reached solve rates that the same number of independent attempts failed to reach within the measured range. The authors also varied action allocation on two games. Two details limit extrapolation. A game counted as solved if any member cleared every level, so the system never had to identify the best submission from ambiguous evidence. And equal output tokens leave input processing, action allowances and concurrency to be accounted for separately. These results motivate measuring success over a range of budgets and recording whether progress is externally observable.

## What does delegation add to a workflow?

[OneFlow (2026)](https://arxiv.org/html/2601.12307v1) examines how far one multi-turn agent can reproduce homogeneous workflows across seven benchmarks. Preserving the sequence of roles and tools in one history can yield comparable performance with savings from cache reuse. This makes a serialized implementation of the workflow a demanding baseline. It also exposes a separate choice about which history each call sees. A single inference slot can serve multiple isolated histories sequentially.

[Recursive Language Models (2025), Table 1](https://arxiv.org/html/2512.24601v1) retain a Python environment containing the input while disabling recursive model calls in an ablation. With Qwen3-Coder, enabling calls raised the OOLONG-Pairs score from 17.34 to 23.11 and lowered mean reported cost from $1.77 to $1.02. On CodeQA the score fell from 66 to 56 and mean cost rose from $0.18 to $0.92. These are observed averages under different execution paths. They cannot establish the effect at a common hard spending limit. The GPT-5 experiments used a smaller model for child calls, which also changes the fixed-model comparison.

At the system level, [Towards a Science of Scaling Agent Systems (2025, revised 2026)](https://arxiv.org/abs/2512.08296v3) compares five architectures across six benchmarks and three model families. The authors report gains on decomposable financial reasoning and losses on sequential planning. Architecture changes several decisions together, including how work is partitioned and results are combined. These findings motivate stratifying tasks by dependencies specified before running the experiment. They leave open whether a particular handoff was worth its cost.

## Where does verification help?

**Selection.** [CodeT (2022)](https://arxiv.org/abs/2207.10397) uses generated tests and agreement among candidate programs to rank solutions. Its gains across code benchmarks illustrate how a fixed pool can yield a better final answer through selection. The tests and candidates may share a misconception. An independent evaluator can measure both the fraction of pools containing a correct candidate and the fraction of submitted programs that pass. Their difference measures missed opportunities when submission is restricted to that pool.

**Repair.** [Is Self-Repair a Silver Bullet for Code Generation? (ICLR 2024)](https://arxiv.org/abs/2306.09896v5) found variable and sometimes negligible gains after accounting for repair cost on HumanEval and APPS. Stronger feedback providers improved outcomes, but introducing one changes the model resources available to the system.

Two 2026 preprints illustrate the importance of the retry control. [Falsification, Not Exposure](https://arxiv.org/html/2606.31511v1) examined 290 task–model pairs for which eight earlier samples had all failed public tests. Adding executable failure facts to the draft improved recovery over showing the draft alone and over a similarly formatted placebo. Yet fresh sampling and the draft with facts each recovered 26 cases at matched generation budgets. Equal counts do not establish equivalence. Recovery meant that at least one candidate passed both public and hidden tests, leaving final selection unresolved.

[Repair, Retry, and the Cost of Hindsight](https://arxiv.org/abs/2610.22698v1) held a failed Lean proof fixed and varied access to the proof, compiler diagnostic and retry instruction. Showing the failed proof increased copying and reduced success. On Qwen, the corresponding diagnostic recovered much of that loss. No one-step condition established an advantage over retrying with the instruction alone. A diagnostic can therefore look valuable partly because another part of the message made the task harder.

## Implications for evaluating Swarm

The following contrasts are proposed controls. They describe what each comparison can establish without assuming that a mechanism improves end-to-end performance.

| Question | Paired comparison | Outcome |
| --- | --- | --- |
| Does information help the recipient? | Start from the same revision and candidates. Compare a relevant message, a format-matched neutral message and silence. Hold routing and the selector fixed. | Count both newly correct and newly incorrect submissions under independent evaluation. |
| Is the handoff useful? | Give the owner and an isolated child the same subtask, evidence, tools and remaining allowance. Include a serialized workflow with the same roles. | Evaluate the integrated artifact and charge for returning and integrating work. |
| Is another check worth buying? | From the same failure, compare a fresh attempt, the draft alone and the draft with a verified diagnostic. Allow saved resources to fund alternatives. | Report candidate availability, actual selection and false acceptance separately. |
| Does the full policy help? | Compare one controller, a fixed group and adaptive Swarm from task start with one frozen checkpoint and the same resource limits. | Report independent task success, realized expenditure and elapsed time, including runs where no intervention occurs. |

A paired intervention estimates a conditional effect on eligible states. An end-to-end comparison must also include the cost of discovering opportunities, missed triggers and failed integrations. For a one-slot experiment, record input and output tokens, cache use, tool execution, retries and final verification across the entire hierarchy. Report paired gains and losses with uncertainty clustered by task when seeds repeat. Keep hidden evaluation unavailable to the controller, and evaluate any decision to retain experience for later tasks in a separate transfer experiment.

## What does one reference answer buy?

[Fan et al. (ISSTA 2024)](https://2024.issta.org/details/issta-2024-papers/51/Oracle-Guided-Program-Selection-from-Large-Language-Models) use distinguishing inputs and a model to identify correct outputs. The [contrast study](../../experiments/contrast/README.md) fixes the input collection and uses an executable reference. This isolates input choice and makes oracle error a separate threat. It does not evaluate the cost of constructing that reference.

[Equivalence class determination](https://las.inf.ethz.ch/files/golovin10near.pdf) studies when further tests can discriminate decisions under a distribution over hypotheses. [Decision tree complexity](https://www.sciencedirect.com/science/article/pii/S030439750100144X) supplies a complementary question. Which coordinates of the input must have been observed to force an answer? For the current experiment one draft read opens a whole row and a reference read opens one column label. The distinction matters when all rows are wrong, even if they agree with each other.
