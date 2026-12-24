"""Post hoc diagnostics. Keep the primary analysis locked."""

import itertools
import json
from pathlib import Path

import audit


def run(groups, alpha):
    fixed = adaptive = 0
    for key, test in groups.items():
        train = tuple(
            sum(h[i] for l, h in groups.items() if l != key) + alpha for i in audit.ROWS
        )
        for split in audit.partitions():
            policy = audit.tree(split, train)[1]
            static = audit.fixed(split, train)[1]
            adaptive += sum(w * audit.run(split, i, policy) for i, w in enumerate(test))
            fixed += sum(w * audit.run(split, i, static) for i, w in enumerate(test))
    return {"fixed": fixed, "adaptive": adaptive}


def pooled_costs(group):
    # Reuse a single row transcript for ALL 15 comparisons, to separate
    # per-comparison accounting from the cost of collecting a whole study.
    splits = list(audit.partitions())
    verdicts = [tuple(audit.delta(split, i) for split in splits) for i in audit.ROWS]

    def cost(order, i):
        possible = list(audit.ROWS)
        total = 0
        for bit in order:
            if any(verdicts[r] != verdicts[r ^ bit] for r in possible):
                total += 1
                possible = [r for r in possible if (r ^ i) & bit == 0]
        if any(verdicts[r] != verdicts[i] for r in possible):
            raise ValueError("Premature termination")
        return total

    prices = [
        tuple(cost(order, i) for i in audit.ROWS)
        for order in itertools.permutations(audit.BITS)
    ]
    spent = 0
    for key, test in group.items():
        train = tuple(
            sum(row[i] for k, row in group.items() if k != key) + 1 for i in audit.ROWS
        )
        _, j = min((audit.dot(train, costs), j) for j, costs in enumerate(prices))
        spent += audit.dot(test, prices[j])
    return {"fixed": spent, "full": 5 * sum(map(sum, group.values()))}


def main():
    data = json.loads(Path(__file__).with_name("histograms.json").read_text())
    output = {}
    for key, input_ in sorted(data.items()):
        g = input_["histograms"]
        output[key] = {
            "per_cell_pseudocount": {alpha: run(g, alpha) for alpha in (0, 1, 8)},
            "all_partitions_at_once": pooled_costs(g),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
