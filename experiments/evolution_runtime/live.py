"""Small external measurement of role selection. Only generated integer puzzles leave this process.

Both policies get the same already-paid pair of responses. Scoring a role is
counterfactual replay, not an estimate of actual billable savings.
"""

import asyncio
import itertools
import json
import random

from pydantic import BaseModel, ConfigDict, Field

from src.coding.budget import token_scope
from src.coding.model import OpenRouterModel
from src.harness.evolution_runtime import evolve


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chosen: list[int] = Field(max_length=10)


def puzzle(i):
    rng = random.Random(582113 + i)
    jobs = []
    for _ in range(8):
        start = rng.randrange(12)
        jobs.append([start, start + rng.randrange(1, 7), rng.randrange(2, 22)])
    return jobs


def value(jobs, chosen):
    if len(set(chosen)) != len(chosen) or any(j < 0 or j >= len(jobs) for j in chosen):
        return -1
    ordered = sorted(jobs[j] for j in chosen)
    if any(a[1] > b[0] for a, b in itertools.pairwise(ordered)):
        return -1
    return sum(j[2] for j in ordered)


def exact(jobs):
    return max(
        value(jobs, x)
        for k in range(len(jobs) + 1)
        for x in itertools.combinations(range(len(jobs)), k)
    )


async def main():
    m = OpenRouterModel(
        {
            "model": "qwen/qwen3.5-9b",
            "temperature": 0,
            "timeout_seconds": 25,
            "provider_retries": 0,
            "max_cost_usd": 0.035,
        }
    )
    if m.base != "https://openrouter.ai/api/v1":
        raise ValueError("Requires OpenRouter")
    rows = []
    with token_scope(48000):
        for i in range(12):
            jobs = puzzle(i)
            draft = []
            for j in sorted(range(len(jobs)), key=lambda j: -jobs[j][2]):
                if value(jobs, [*draft, j]) >= 0:
                    draft.append(j)
            optimum = exact(jobs)
            roles = [
                f"Repair this feasible greedy draft {draft}. Check if replacing one job by several raises profit.",
                "Independently solve using weighted interval scheduling dynamic programming.",
            ]
            answers = [None, None]
            for k in (i % 2, 1 - i % 2):
                prompt = (
                    "Maximize total profit of non-overlapping jobs [start,end,profit]. Touching endpoints allowed. "
                    "Return chosen zero-based indices. "
                    + roles[k]
                    + " Jobs "
                    + json.dumps(jobs)
                )
                try:
                    answer = await m.bounded_call(
                        [
                            {
                                "role": "system",
                                "content": "Return only a JSON object with chosen, a list of integers.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        Answer,
                        "low",
                        400,
                    )
                except Exception as exc:
                    print(
                        json.dumps(
                            {"error": type(exc).__name__, "i": i, "calls": m.calls}
                        ),
                        flush=True,
                    )
                    raise
                answers[k] = answer.chosen
            a, b = [int(value(jobs, x) == optimum) for x in answers]
            rows.append({"a": a, "b": b, "context": 1})
            print(
                json.dumps(
                    {
                        "i": i,
                        "answers": answers,
                        "a": a,
                        "b": b,
                        "draft": value(jobs, draft),
                        "optimum": optimum,
                        "calls": m.calls,
                        "tokens": m.usage()["tokens"],
                        "cost": m.cost,
                    }
                ),
                flush=True,
            )
    # No held-out outcomes enter evolution. Includes all failures.
    g, state, gap = evolve(rows[:8])
    outcomes = [
        sum((r["a"], r["b"], max(r["a"], r["b"]))[j] for r in rows[8:])
        for j in range(3)
    ]
    print(
        json.dumps(
            {
                "train": 8,
                "test": 4,
                "selected": g[1],
                "gate": state,
                "gap": gap,
                "correct": outcomes,
                "model": m.name,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
