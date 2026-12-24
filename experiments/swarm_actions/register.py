"""Reproduce the discovery batch using frozen 9B responses and a trusted checker."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_advice.seed import check
from src.harness.actions import Library, Rule
from src.harness.recovery import Journal

from .discover import ROOT, SEEDS, engine


def example(name, value):
    a, b = value if isinstance(value, tuple) else (value, 0)
    if name == "mask":
        expected = "0" <= a <= "9"
    elif name == "geomean":
        expected = math.isqrt(a)
    elif name == "radius":
        expected = math.isqrt(a - 1) + 1 if a else 0
    elif name == "tiles":
        expected = a // b
    else:
        expected = -(-a // b)
    return f"unit({a!r},{b!r})=={expected!r}"


def library(db):
    batch = json.loads((ROOT / "proposals.json").read_bytes())
    lib = Library(db, "public", "python-v1")
    trace = {}
    for name in sorted(batch):
        fact, pattern, _, w, c, r = SEEDS[name]
        inputs = [example(name, v) for v in (w, c, r)]
        source = "def unit(a,b):\n    import math\n    return " + pattern.replace(
            "X", "a"
        ).replace("Y", "b")
        answers = [
            json.loads((ROOT / "calls" / (ref + ".json")).read_bytes())["source"]
            for ref in batch[name]
        ]
        trace[name] = lib.discover(
            name,
            fact,
            pattern,
            source,
            propose=lambda f, p, x, i, answers=answers: answers[i],
            check=check,
            witness=inputs[0],
            challenge=inputs[1],
            regression=inputs[2],
        )
    engine.freeze(
        ROOT / "library.json",
        {"trace": trace, "rules": [asdict(r) for r in lib.snapshot("target")]},
    )
    return lib


def revoke_canary(db):
    # A hypothetical overfit patch passes three public cases, but also rejects 0.
    lib = Library(db, "audit-only", "python-v1")
    rule = Rule.parse(
        "ascii-char", "X.isdigit()", "X.isascii() and X.isdigit() and X != '0'"
    )
    src = "def unit(a,b): return a.isdigit()"
    args = {
        "origin": "seed",
        "source": src,
        "witness": example("mask", "²"),
        "challenge": example("mask", "٢"),
        "regression": example("mask", "5"),
        "check": check,
    }
    assert lib.admit(rule, **args)
    assert lib.audit(rule, src, example("mask", "0"), check)
    assert not Library(db, "audit-only", "python-v1").snapshot("next")
    assert not lib.admit(rule, **args)


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        db = Journal(Path(d) / "db")
        print(library(db).snapshot("target"))
        revoke_canary(db)
