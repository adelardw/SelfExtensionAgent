"""Offline search on archived first waves. Never loads evaluation projects or private scores."""

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from src.coding.swarm_policy import FAMILIES, MODEL, ROLES, decode

ROOT = Path(__file__).parent
LEGACY = ROOT.parent / "swarm_trials"
ARCHIVES = (
    "dynamic",
    "evidence",
    "final_run",
    "followup",
    "fresh_run",
    "integration",
    "projects",
    "second",
    "transfer",
)
FAMILY = {"swe": "general", "ml": "prediction", "math": "proof"}


def samples():
    for name in ARCHIVES:
        manifest = json.loads((LEGACY / name / "manifest.json").read_bytes())
        if manifest["settings"]["adaptive"]["required_checks"] != ["public"]:
            raise ValueError("Ambiguous legacy check")
        for path in sorted((LEGACY / name).glob("*-adaptive.json")):
            row = json.loads(path.read_bytes())
            if row["usage"]["model"] != MODEL or row["problems"]:
                continue
            events = row["trace"]
            branches = {
                e["actor"]: e
                for e in events
                if e["text"] == "branch"
                and e["parent"] == "main"
                and e["mode"] in ROLES
            }
            if len(branches) != 3 or {b["mode"] for b in branches.values()} != set(
                ROLES
            ):
                continue
            if not any(
                e["text"] == "preview" and e["actor"] == "main" and not e["ok"]
                for e in events
            ):
                continue
            # Duplicate or skipped candidates generate no extra first-wave coverage.
            hits = {
                branches[e["actor"]]["mode"]
                for e in events
                if e["text"] == "preview"
                and e["actor"] in branches
                and e["ok"]
                and e.get("check", "public") == "public"
            }
            yield {
                "family": FAMILY[row["domain"]],
                "group": (row["stage"], row["case"]),
                "hits": sorted(hits),
                "bytes": {b["mode"]: b["context_bytes"] for b in branches.values()},
                "trace": str(path.relative_to(LEGACY)),
                "hash": hashlib.sha256(path.read_bytes()).hexdigest(),
            }


def credit(hits):
    """Exact Shapley allocation for v(S)=1 if S intersects the observed hit set."""
    return {k: float(k in hits) / max(1, len(hits)) for k in ROLES}


def waves(genome):
    order, cuts, n = genome
    result = []
    for i, k in enumerate(order[:n]):
        if not i or (cuts & (1 << (i - 1))):
            result.append([])
        result[-1].append(k)
    return result


def utility(genome, row):
    reward = 0
    for wave in waves(genome):
        reward -= (
            0.028 + 0.036 * len(wave) + sum(row["bytes"][k] for k in wave) / 250000
        )
        if set(wave).intersection(row["hits"]):
            reward += 1
            break
    return reward


def objective(genome, rows):
    totals = Counter()
    counts = Counter(r["group"] for r in rows)
    for r in rows:
        totals[r["group"]] += utility(genome, r) / counts[r["group"]]
    return mean(totals.values())


def evolve(rows, seed):
    """Rank selection, order-preserving crossover, mutation, exhaustive small-space audit."""
    rng = random.Random(seed)
    credits = {k: mean(credit(r["hits"])[k] for r in rows) for k in ROLES}
    order = tuple(sorted(ROLES, key=lambda k: -credits[k]))
    all_genomes = list(
        itertools.product(itertools.permutations(ROLES), range(4), range(4))
    )
    score = {g: objective(g, rows) for g in all_genomes}

    def rank(g):
        # Prefer earlier high marginal contributors when measured utility ties.
        return (
            round(score[g], 12),
            sum(credits[k] / (i + 1) for i, k in enumerate(g[0][: g[2]])),
            g,
        )

    population = rng.sample(all_genomes, 10) + [
        (order, 0, 3),
        (order, 3, 2),
        (order, 0, 0),
    ]
    trace = []
    for _ in range(12):
        elite = sorted(set(population), key=rank, reverse=True)[:5]
        trace.append(round(score[elite[0]], 7))
        population = elite + rng.sample(all_genomes, 4)
        for _ in range(12):
            left, a, b = rng.choice(elite)
            right, c, d = rng.choice(elite)
            prefix = left[: rng.randint(1, 2)]
            child = list(prefix + tuple(k for k in right if k not in prefix))
            if rng.random() < 0.25:
                rng.shuffle(child)
            cuts = (
                rng.choice((a, c)) ^ (1 << rng.randrange(2))
                if rng.random() < 0.3
                else rng.choice((a, c))
            )
            population.append(
                (tuple(child), cuts, rng.choice([b, d, rng.randrange(4)]))
            )
    best = max(population, key=rank)
    return waves(best), {
        "shapley": credits,
        "groups": len({r["group"] for r in rows}),
        "evolved_score": score[best],
        "grid_max": max(score.values()),
        "full_wave_score": score[(order, 0, 3)],
        "history": trace,
    }


def fit(rows, seed=416):
    model = {"model": MODEL, "version": 1, "policies": {}}
    report = {}
    for i, family in enumerate(FAMILIES):
        subset = [r for r in rows if r["family"] == family]
        policy, details = evolve(subset, seed + i)
        # Controlled deterministic fallbacks. These are not identified by first-wave data.
        follow = {
            "general": ["compose", "contract", "repair"],
            "prediction": ["compose", "repair"],
            "proof": ["repair"],
        }[family]
        model["policies"][family] = {
            "waves": policy,
            "support": len(subset),
            "follow": follow,
        }
        report[family] = details
    decode(model)
    return model, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = list(samples())
    model, report = fit(rows)
    for k, data in report.items():
        print(
            k,
            model["policies"][k],
            data["shapley"],
            data["evolved_score"],
            data["grid_max"],
        )
    content = json.dumps(model, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(content)
        with args.out.with_suffix(".fit").open("x") as f:
            json.dump({"scores": report, "samples": rows}, f, indent=2, sort_keys=True)
    else:
        assert (
            ROOT.parents[1] / "src/coding/swarm_portfolio.json"
        ).read_text() == content
        assert json.loads((ROOT / "training.json").read_bytes()) == json.loads(
            json.dumps({"scores": report, "samples": rows})
        )


if __name__ == "__main__":
    main()
