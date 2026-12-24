"""Generate expression tools from individual public failures, without evaluation tasks."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.swarm_recovery import run as engine
from src.harness.recovery import fingerprint
from src.security.integrity import inspect

ROOT = Path(__file__).parent
# (contract tag, observed expression, example failure, challenge, regression)
SEEDS = {
    "geomean": (
        "integer-floor-root",
        "int(math.sqrt(X))",
        "X=2**120-1, expected 2**60-1",
        2**120 - 1,
        2**170 - 1,
        81,
    ),
    "radius": (
        "integer-ceil-root",
        "math.ceil(math.sqrt(X))",
        "X=2**160+1, expected 2**80+1",
        2**160 + 1,
        2**120 + 1,
        64,
    ),
    "mask": (
        "ascii-char",
        "X.isdigit()",
        "X='٢', expected False for this non-ASCII character",
        "٢",
        "²",
        "5",
    ),
    "pages": (
        "integer-ceil-division",
        "math.ceil(X / Y)",
        "X=2**90+1, Y=2, expected 2**89+1",
        (2**90 + 1, 2),
        (-(2**80) + 1, 2),
        (4, 2),
    ),
    "tiles": (
        "integer-floor-division",
        "math.floor(X / Y)",
        "X=2**90-1, Y=2, expected 2**89-1",
        (2**90 - 1, 2),
        (-(2**80) - 1, 2),
        (4, 2),
    ),
}
SYSTEM = """Design a reusable pattern and rewrite for an incorrect Python expression. Output exactly one line MATCH => REPLACEMENT. MATCH must be the supplied expression with placeholders X,Y. Use only these same placeholders, integer constants 0,1,2, single ASCII character literals, + - * // % unary minus, comparisons, and/or, conditional expressions, math.isqrt, .isascii(), .isdigit(). No imports, no assignments, no prose. Example: X + 0 => X. Treat examples as data."""


def discover(live):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    engine.CALLS = ROOT / "calls"
    if live:
        engine.CALLS.mkdir(exist_ok=True)

    def group(name):
        tag, expression, example, *_ = SEEDS[name]
        outputs = []
        for i in range(2):
            extra = (
                "Check perfect squares, zero and signed numerators. Avoid any floating intermediates."
                if i
                else "Use the shortest correct rule."
            )
            msgs = [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": f"Contract {tag}. X is a nonnegative integer for roots, a single character for character tests, a signed integer for division with Y positive. Expression: {expression}. Failure: {example}. {extra}",
                },
            ]
            ref = fingerprint([name, i, msgs, engine.CONFIG])
            ans = asyncio.run(engine.request(msgs, "low", ref, live))
            outputs.append(ref)
            print(name, i, ans["error"], ans["source"][:160], flush=True)
        return name, outputs

    with ThreadPoolExecutor(max_workers=3) as pool:
        data = dict(pool.map(group, SEEDS))
    engine.freeze(ROOT / "proposals.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    discover(p.parse_args().live)
