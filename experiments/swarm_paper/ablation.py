"""Exploratory offline ablations. Nothing here changes the shipped profile."""

import itertools
from statistics import mean
from unittest.mock import patch

from experiments.swarm_policy import train
from experiments.swarm_policy.offline import assess, average


def ablate():
    rows = list(train.samples())
    folds = []
    grid = list(
        itertools.product(itertools.permutations(train.ROLES), range(4), range(4))
    )
    for i, family in enumerate(train.FAMILIES):
        subset = [r for r in rows if r["family"] == family]
        for group in sorted({r["group"] for r in subset}):
            training = [r for r in subset if r["group"] != group]
            test = [r for r in subset if r["group"] == group]
            seed = 416 + i
            policy, fit = train.evolve(training, seed)
            with patch.object(
                train, "credit", lambda hits: dict.fromkeys(train.ROLES, 0.0)
            ):
                neutral, _ = train.evolve(training, seed)

            def marginal(k, training=training):
                return mean(train.credit(r["hits"])[k] for r in training)

            def rank(g, training=training, marginal=marginal):
                return (
                    round(train.objective(g, training), 12),
                    sum(marginal(r) / (j + 1) for j, r in enumerate(g[0][: g[2]])),
                    g,
                )

            exact = train.waves(max(grid, key=rank))
            pooled = train.evolve([r for r in rows if r["group"] != group], seed)[0]
            options = {
                "full": [list(train.ROLES)],
                "repair": [["repair"]],
                "shapley": [
                    [r] for r in sorted(train.ROLES, key=lambda r: -marginal(r))
                ],
                "evolved": policy,
                "no_credit": neutral,
                "grid": exact,
                "pooled": pooled,
            }
            folds.append(
                {
                    "group": list(group),
                    "family": family,
                    "schedules": options,
                    "fit_gap": fit["grid_max"] - fit["evolved_score"],
                    "heldout": {
                        key: average([assess(waves, r) for r in test])
                        for key, waves in options.items()
                    },
                }
            )
    return {
        "folds": folds,
        "means": {
            key: average([f["heldout"][key] for f in folds])
            for key in folds[0]["heldout"]
        },
        "different_schedules": {
            key: sum(f["schedules"][key] != f["schedules"]["evolved"] for f in folds)
            for key in ("grid", "pooled", "no_credit")
        },
    }


def replay():
    """Reproduce folds with only the frozen preview table and standard library."""
    import json
    from pathlib import Path

    samples = json.loads((train.ROOT / "training.json").read_bytes())["samples"]
    for row in samples:
        row["group"] = tuple(row["group"])
    with patch.object(train, "samples", lambda: samples):
        result = ablate()
    if result != json.loads(Path(__file__).with_name("ablation.json").read_bytes()):
        raise ValueError("Archived and reconstructed ablations disagree")
    print("Replayed", len(result["folds"]), "folds", result["different_schedules"])


if __name__ == "__main__":
    replay()
