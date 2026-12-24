"""Exact coalition values on archived, isolated role outputs. No model or code execution."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

from experiments.swarm_loops.analyze import ROOT as ARCHIVE
from experiments.swarm_loops.analyze import read, summary
from experiments.swarm_loops.run import SUITE, digest, freeze
from src.harness.loops import LoopSwarm, extract, render

ROOT = Path(__file__).resolve().parent
ROLES = ("implement", "reason", "boundary", "independent")


def shapley(values):
    """v[mask] is the value of the coalition indicated by the set bits."""
    n = len(values).bit_length() - 1
    if n < 1 or len(values) != (1 << n):
        raise ValueError("Incomplete coalition table")
    shares = []
    for i in range(n):
        bit = 1 << i
        shares.append(
            sum(
                Fraction(values[mask | bit] - v, n * comb(n - 1, mask.bit_count()))
                for mask, v in enumerate(values)
                if not mask & bit
            )
        )
    if sum(shares) != values[-1] - values[0]:
        raise ArithmeticError("Conservation failed")
    return shares


def table(case):
    task = SUITE[case]
    session = read(ARCHIVE / "selection" / (case + "-pool.json"))
    grades = read(ARCHIVE / "census" / (case + ".json"))
    stress = read(ARCHIVE / "stress.json") if case == "cache" else {}
    names = tuple(task.tests)
    entries = []
    for event, name in zip(
        [e for e in session["events"] if e["kind"] == "ask"],
        session["used"],
        strict=True,
    ):
        call = read(ARCHIVE / "calls" / (name + ".json"))
        units = extract(call["source"], event["actor"], event["targets"], names)
        if (
            event["role"] != ROLES[len(entries)]
            or {k: v.key for k, v in units.items()} != event["units"]
        ):
            raise ValueError("Inconsistent role or draft")
        entries.append(units)
    if len(entries) != 4:
        raise ValueError("Missing drafts")
    result = {
        name: []
        for name in (
            "whole_public",
            "whole_strict",
            "mix_public",
            "mix_strict",
            "mix_stress",
        )
    }
    for mask in range(16):
        engine = LoopSwarm(names, None, None)
        for k, entry in enumerate(entries):
            if mask & (1 << k):
                engine.add(entry)
        for group, rows in [("whole", engine.originals), ("mix", engine.candidates())]:
            ids = {
                digest(render(row, names).encode())
                for row in rows
                if set(row) == set(names)
            }
            if (
                mask == 15
                and sorted(ids)
                != grades["pools"]["pool-whole" if group == "whole" else "pool"]
            ):
                raise ValueError("Census mismatch")
            for j, label in enumerate(("public", "strict")):
                result[group + "_" + label].append(
                    int(any(grades["grades"][h][j] for h in ids))
                )
            if group == "mix":
                result["mix_stress"].append(
                    int(
                        any(grades["grades"][h][1] and stress.get(h, True) for h in ids)
                    )
                )
    for values in result.values():
        if any(
            v > values[m | (1 << i)] for m, v in enumerate(values) for i in range(4)
        ):
            raise ValueError("Expected nested portfolios")
    return {
        k: {
            "coalitions": v,
            "credit": [str(s) for s in shapley(v)],
            "minimal": [
                m
                for m, x in enumerate(v)
                if x and all(not v[m ^ (1 << i)] for i in range(4) if (m >> i) & 1)
            ],
        }
        for k, v in result.items()
    }


def held_out(tables, width):
    """Compare role choice by training-only public credit against a random fixed-size subset.
    The reward here is oracle coverage in the archived pool, not actual delivery."""
    totals = Counter()
    choices = {}
    masks = [sum(1 << i for i in group) for group in combinations(range(4), width)]
    for case, data in tables.items():
        labels = data["mix_strict"]["coalitions"]
        choices[case] = {}
        for target in ("whole_public", "mix_public"):
            train = [v[target] for k, v in tables.items() if k != case]
            ranking = sorted(
                range(4), key=lambda i: -sum(Fraction(t["credit"][i]) for t in train)
            )
            m = sum(1 << i for i in ranking[:width])
            choices[case][target] = m
            totals[target] += labels[m]
        best = max(
            masks,
            key=lambda m: sum(
                v["mix_public"]["coalitions"][m] for k, v in tables.items() if k != case
            ),
        )
        choices[case]["grid"] = best
        totals["grid"] += labels[best]
        totals["first"] += labels[masks[0]]
        totals["random_expected"] += Fraction(sum(labels[m] for m in masks), len(masks))
        totals["oracle"] += max(labels[m] for m in masks)
    return {"tasks": choices, "coverage": {k: str(v) for k, v in totals.items()}}


def audit():
    summary()
    tables = {case: table(case) for case in SUITE}
    report = {
        "roles": list(ROLES),
        "tasks": tables,
        "held_out": {str(w): held_out(tables, w) for w in (1, 2, 3)},
    }
    for case, t in tables.items():
        if t["mix_strict"]["coalitions"][-1]:
            print(
                case,
                t["whole_strict"]["credit"],
                t["mix_strict"]["credit"],
                t["mix_strict"]["minimal"],
            )
    for w, d in report["held_out"].items():
        print(w, d["coverage"])
    return report


if __name__ == "__main__":
    freeze(ROOT / "credit.json", audit())
