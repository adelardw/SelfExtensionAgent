"""Optional challenges for single pure functions with sparse literal contracts.

Predictions never enter the binding contract. A second worker derives a whole
alternative without seeing either the draft or the first worker's predictions.
A disagreement blocks positive memory credit even if a replacement is selected.
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
from dataclasses import replace

from src.security.sensitive import SecurityViolation

from .action_policy import Room
from .crosscheck import Panel, fingerprint, fresh, propose, room, simple_source
from .joint import risks
from .probes import Law
from .recovery_cost import Quote, choose


def bounded(value, depth=0):
    if depth > 4:
        return False
    if isinstance(value, list):
        return len(value) <= 12 and all(bounded(x, depth + 1) for x in value)
    if isinstance(value, str):
        return value.isprintable() and len(value) <= 64
    return type(value) is bool or (type(value) is int and abs(value) <= 10000)


def literal_pairs(raw, name):
    """Parse data, never evaluate a proposed assertion or compile it as code."""
    if len(raw) > 2048 or len(raw.splitlines()) > 8:
        return []
    pairs = []
    for line in raw.splitlines():
        try:
            (stmt,) = ast.parse(line.strip()).body
            if not isinstance(stmt, ast.Assert) or stmt.msg is not None:
                continue
            expr = stmt.test
            if not (
                isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], ast.Eq)
                and isinstance(expr.left, ast.Call)
                and isinstance(expr.left.func, ast.Name)
                and expr.left.func.id == name
                and not expr.left.keywords
            ):
                continue
            args = [ast.literal_eval(a) for a in expr.left.args]
            answer = ast.literal_eval(expr.comparators[0])
            if bounded(args) and bounded(answer):
                pairs.append([args, answer])
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            continue
    return pairs


def challenges(raw, controls):
    """Reject ambiguous, oversized or non-discrete predictions as a unit."""
    if len(raw) > 2048:
        return ()
    try:
        pairs = json.loads(raw)
    except (ValueError, RecursionError):
        return ()
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 4:
        return ()
    name = controls[0].names
    seen = [case.inputs[0][0] for case in controls]
    result = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            return ()
        args, y = pair
        if not isinstance(args, list) or not bounded(args) or not bounded(y):
            return ()
        if not any(
            len(args) == len(x)
            and all(type(a) is type(b) for a, b in zip(args, x, strict=True))
            and type(y) is type(expected)
            for law in controls
            for x, expected in law.inputs
        ):
            return ()
        if args in seen:
            if any(
                args == x and y != v
                for law in (*controls, *result)
                for x, v in law.inputs
            ):
                return ()
            continue
        seen.append(args)
        result.append(Law("example", name, (pair,)))
    return tuple(result)


def admission(s, flags):
    o = s.o
    cfg = o.harness.config
    available = Room.read(o)
    available = replace(available, workers=min(available.workers, s.capacity()))
    limit = cfg.get("max_cost_usd")
    funds = (
        math.inf
        if limit is None
        else max(
            0,
            limit
            - o.parent_usd
            - getattr(o.model, "cost", 0)
            - getattr(o.model, "reserved", 0),
        )
    )
    rate = max(
        float(cfg.get("max_input_usd_per_million", 0.30)),
        float(cfg.get("max_output_usd_per_million", 2)),
    )
    tokens = 10000 + len(s.task.encode()) // 2
    cost = Quote(tokens, 2, 48, tokens * rate / 1e6)
    return (
        choose(
            s.record,
            available,
            funds,
            {"challenge": 0.65 + 0.07 * len(flags)},
            {"challenge": cost},
            stage="refutation",
        )
        == "challenge"
    )


def eligible(s, original):
    if (
        not s.contract
        or s.contract[0] != s.path
        or s.project
        or s.verification.panel
        or s.verification.fixture
        or s.disputed(s.path, fingerprint(original))
        or s.path in (getattr(s.o.ws, "repair_references", None) or {})
    ):
        return ()
    laws = s.contract[3]
    if not 1 <= len(laws) <= 3 or len({law.names for law in laws}) != 1:
        return ()
    if any(law.kind != "example" or len(law.inputs) != 1 for law in laws):
        return ()
    args, y = laws[0].inputs[0]
    if (
        not args
        or not bounded(args)
        or not bounded(y)
        or not simple_source(original, laws[0].names[0])
    ):
        return ()
    return laws


async def challenge(s, original):
    controls = eligible(s, original)
    if not controls or not fresh(s):
        return original
    flags = risks({s.path: original}, "discrete")
    if not flags or not admission(s, flags) or not room(s, 2):
        return original
    name = controls[0].names[0]
    spec = Panel(name, False, tuple(l.inputs[0] for l in controls), ())
    method = (
        "assertions"
        if s.o.harness.config.get("swarm_literal_examples", True) is True
        else "examples"
    )
    proposal = await propose(s, spec, "main", method=method)
    if not proposal or not fresh(s):
        return original
    raw = proposal[1]
    if method == "assertions":
        raw = json.dumps(literal_pairs(raw, name))
    panel = challenges(raw, controls)
    s.record(
        "refute-panel", count=len(panel), actor=proposal[0], flags=flags, format=method
    )
    if not panel:
        return original
    labels = {case.label for case in panel}

    async def measure(text):
        report = await s.o.control.call(lambda: s.probe_candidate(text, panel))
        if (
            not report
            or not fresh(s)
            or report.inconclusive
            or report.passed & report.failed
            or report.passed | report.failed != labels
        ):
            return None
        return report.failed

    failed = await measure(original)
    if failed is None:
        return original
    s.record("refute-observe", failed=len(failed), count=len(panel))
    if not failed:
        return original
    # A model prediction cannot invalidate a public pass, but don't learn it as a success.
    s.mark_disputed(fingerprint(original))
    if not room(s, 1):
        return original
    # The designer cannot feed outputs, code or instructions into the contender.
    other = await propose(s, spec, "main", method="contender")
    if not other or not fresh(s) or s.digest_seen(other[1]):
        return original
    actor, source = other
    await s.evaluate(actor, source)
    if source not in s.passing or not fresh(s):
        s.record("refute-retain", reason="registered-check")
        return original
    if (
        await measure(source) != frozenset()
        or await measure(original) != failed
        or await measure(source) != frozenset()
    ):
        s.record("refute-retain", reason="unconfirmed")
        return original
    s.mark_disputed(fingerprint(source))
    s.record("refute-select", actor=actor, witnesses=len(failed), credit=False)
    return source


async def reconsider(s, original, remaining):
    try:
        seconds = min(60, remaining, Room.read(s.o).seconds)
        if seconds >= 48:
            async with asyncio.timeout(seconds):
                return await challenge(s, original)
    except SecurityViolation:
        raise
    except (
        ValueError,
        TypeError,
        TimeoutError,
        RecursionError,
        OverflowError,
        OSError,
        SyntaxError,
    ) as exc:
        s.record("refute-retain", reason=type(exc).__name__)
    return original
