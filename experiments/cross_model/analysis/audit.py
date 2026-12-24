"""Audit the recorded model receipts and summarize paired changes by task."""

import ast
import json
import random
from collections import Counter
from pathlib import Path

from experiments.swarm_recovery.run import freeze

ROOT = Path(__file__).resolve().parents[1]


def paired(table, arm, base):
    deltas = Counter()
    changes = Counter()
    for (_, key), scores in table.items():
        delta = int(scores[arm]) - int(scores[base])
        changes[delta] += 1
        deltas[key] += delta
    rng = random.Random(23071)
    clusters = list(deltas.values())
    samples = sorted(sum(rng.choices(clusters, k=len(clusters))) for _ in range(10000))
    return {
        "won": changes[1],
        "lost": changes[-1],
        "tie": changes[0],
        "delta_pp": round(sum(clusters) * 100 / len(table), 2),
        "task_bootstrap_95_pp": [
            round(samples[i] * 100 / len(table), 2) for i in [249, 9749]
        ],
    }


def audit(root):
    configs = json.loads((ROOT / "manifest.json").read_text())["models"]
    keys = set(
        json.loads((root / "manifest.json").read_text())[
            "selection" if root == ROOT else "tasks"
        ]
    )
    rows = json.loads((root / "scores.json").read_text())
    arms = {"direct", "solo", "fixed", "adaptive"}
    if root != ROOT:
        arms.add("original")
    table = {}
    traces = Counter()
    calls = Counter()
    endpoints = Counter()
    errors = Counter()
    syntax = Counter()
    for model, config in configs.items():
        folder = root / model
        selection = json.loads((folder / "selection.json").read_text())
        assert set(selection) == keys
        seen = set()
        for runs in selection.values():
            assert set(runs) == arms
            first = runs["direct"]["used"][0]
            for arm, run in runs.items():
                assert run["used"][0] == first or arm == "original"
                assert len(run["used"]) in (
                    {"solo": {3}, "fixed": {3}, "adaptive": {1, 2, 3}}.get(arm, {1})
                )
                seen.update(run["used"])
                if arm in {"original", "direct"}:
                    text = json.loads(
                        (folder / (run["used"][0] + ".json")).read_text()
                    )["source"]
                    try:
                        ast.parse(text)
                        if text.strip():
                            syntax[model + "-" + arm] += 1
                    except SyntaxError:
                        pass
            a = runs["adaptive"]
            traces["vetoes"] += a["vetoes"]
            traces["steps-" + str(len(a["used"]))] += 1
            for turn in a["trace"]:
                traces[turn["role"]] += 1
                traces["negative"] += int(bool(turn["negative"]))
                if turn["actor"] == "peer":
                    assert turn["reads"] == 0
        assert seen == {f.stem for f in folder.glob("?" * 64 + ".json")}
        for ref in sorted(seen):
            row = json.loads((folder / (ref + ".json")).read_text())
            u = row["usage"]
            assert u["model"] == config["model"] and u["calls"] == 1
            assert (
                u["cost"] <= config["max_cost_usd"]
                and u["tokens"] <= config["max_total_tokens"]
            )
            calls.update(
                {
                    k: u[k]
                    for k in [
                        "tokens",
                        "cost",
                        "calls",
                        "cost_estimated",
                        "failed_requests",
                    ]
                }
            )
            endpoints.update(u["endpoints_used"])
            if row["error"]:
                errors[row["error"]] += 1
    for r in rows:
        k = r["model"], r["key"]
        assert (
            k[0] in configs and k[1] in keys and r["arm"] not in table.setdefault(k, {})
        )
        table[k][r["arm"]] = r["passed"]
    assert len(table) == len(configs) * len(keys) and all(
        set(t) == arms for t in table.values()
    )

    def totals(subset):
        return {
            arm: {
                k: round(sum(r[k] for r in subset if r["arm"] == arm), 9)
                for k in ["passed", "tokens", "cost", "calls", "errors"]
            }
            for arm in arms
        }

    return {
        "physical": dict(calls),
        "errors": dict(errors),
        "providers": dict(endpoints),
        "syntax_valid_direct": dict(syntax),
        "adaptive_events": dict(traces),
        "overall": totals(rows),
        "models": {m: totals([r for r in rows if r["model"] == m]) for m in configs},
        "suites": {
            s: totals([r for r in rows if r["key"].startswith(s + "-")])
            for s in ("gsm", "human", "mbpp")
        },
        "contrasts": {
            a + "-" + b: paired(table, a, b)
            for a, b in [
                ("adaptive", "solo"),
                ("adaptive", "direct"),
                ("adaptive", "fixed"),
            ]
            + ([("direct", "original")] if "original" in arms else [])
        },
    }


if __name__ == "__main__":
    for directory in [ROOT, ROOT / "replication"]:
        result = audit(directory)
        freeze(directory / "audit.json", result)
        print(
            directory.name,
            result["physical"],
            result["contrasts"],
            result["adaptive_events"],
        )
