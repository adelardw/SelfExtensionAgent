"""Session-local, advisory experiments on weakly specified module previews.

Only the generated inputs may cross the sibling boundary. Never promote a
prediction to a required test or use agreement as a receipt for memory.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from src.coding.swarm_graph import _path
from src.security.sensitive import SecurityViolation

from .action_policy import Room
from .crosscheck import Panel, fresh, propose
from .joint import risks
from .recovery import fingerprint
from .recovery_cost import Quote, choose
from .refutation import bounded, literal_pairs
from .representation_check import _identifier
from .representation_runtime import imports, run_one


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Claim:
    check: str
    function: str
    symptoms: tuple[str, ...]
    arity: int
    revision: int
    source: str
    dependencies: tuple[str, ...]
    input_versions: tuple[tuple[str, str], ...] = ()

    @property
    def key(self):
        return fingerprint(vars(self))


def identify(s, source):
    """Use a sparse, explicit public contract. Never load an evaluator's hidden suite."""
    name = s.hierarchy.stage
    graph = s.hierarchy.graph
    spec = graph.plan[name]
    if not _identifier(s.path[:-3]) or len(source.encode()) > 7500:
        return None
    tests = [
        f
        for f in spec["inputs"]
        if Path(f).name.startswith("test_") and f.endswith(".py")
    ]
    if len(tests) != 1:
        return None
    ws = s.o.ws
    path = ws.path(_path(ws, tests[0]))
    if path.stat().st_size > 2048 or tests[0] in ws.changed:
        return None
    public = path.read_bytes()
    if len(public) > 2048:
        return None
    fixture = ast.parse(public).body
    if len(fixture) != 2 or not isinstance(fixture[1], ast.Assert):
        return None
    imp = fixture[0]
    if (
        not isinstance(imp, ast.ImportFrom)
        or imp.level
        or imp.module != s.path[:-3]
        or len(imp.names) != 1
        or imp.names[0].asname
    ):
        return None
    fn = imp.names[0].name
    if not _identifier(fn) or not re.search(r"\b" + re.escape(fn) + r"\s*\(", s.task):
        return None
    tree = ast.parse(source)
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn]
    if len(entries) != 1:
        return None
    args = entries[0].args
    arity = len(args.args) + len(args.posonlyargs)
    if not 1 <= arity <= 5 or args.vararg or args.kwonlyargs or args.kwarg:
        return None
    flags = risks({s.path: source}, "discrete")
    deps = imports(s, name, tree, declared=True)
    if deps is None:
        return None
    return Claim(
        name,
        fn,
        tuple(flags),
        arity,
        ws.revision,
        digest(source),
        tuple(sorted(deps)),
        tuple(
            (k, hashlib.sha256(data).hexdigest())
            for k, data in sorted({**deps, tests[0]: public}.items())
        ),
    )


def margin(before, after, errors):
    """Guaranteed gain in match count if at most errors panel labels are wrong."""
    if len(before) != len(after) or type(errors) is not int or errors < 0:
        raise ValueError("Invalid panel or uncertainty radius")
    return sum(after) - sum(before) - 2 * errors


def panel(raw, claim):
    """Only bounded literal data. Drop contradictory labels, never run model test text."""
    pairs = {}
    for args, answer in literal_pairs(raw, claim.function):
        if len(args) != claim.arity or not bounded(args) or len(json.dumps(args)) > 240:
            continue
        key = json.dumps(args)
        if key in pairs and json.dumps(pairs[key][1]) != json.dumps(answer):
            return ()
        pairs[key] = (args, answer)
    return tuple(list(pairs.values())[:3])


def allowed(s):
    o = s.o
    cfg = o.harness.config
    policy = getattr(s.joint, "collective", None)
    return bool(
        s.stage_preview
        and s.verification
        and s.recovery
        and not s.expected
        and not s.project
        and cfg.get("swarm_unified")
        and policy
        and policy.control
        and policy.addressed
        and cfg.get("swarm_exchange") == "auto"
        and cfg.get("swarm_sequential_peer", True) is True
        and cfg.get("swarm_edge_mask", 3) & 1
        and cfg.get("swarm_crosscheck", True) is True
        and not o.scheduler.harnesses.enabled
        and int(o.config.get("max_branches", 3)) >= 2
        and "read" in o.scheduler.nodes["main"].tools
        and "probe" in getattr(o.ws, "verifier_tools", ())
        and not getattr(o.harness, "acceptance_references", None)
    )


def current(s, *actors):
    control = s.o.control
    return (
        fresh(s)
        and not control.pending
        and not control.version()
        and not s.hierarchy.graph.damaged
        and all(
            not control.version(a)
            and not control.is_cancelled(a)
            and not s.o.scheduler.nodes[a].generation
            for a in actors
        )
    )


def admit(s, claim, *, repair=False):
    """An ordinal risk score and a quote for the entire remaining path."""
    o, cfg = s.o, s.o.harness.config
    room = Room.read(o)
    room = replace(room, workers=min(room.workers, s.capacity()))
    funds = cfg.get("max_cost_usd")
    funds = (
        math.inf
        if funds is None
        else max(
            0,
            funds
            - o.parent_usd
            - getattr(o.model, "cost", 0)
            - getattr(o.model, "reserved", 0),
        )
    )
    rate = max(
        float(cfg.get("max_input_usd_per_million", 0.3)),
        float(cfg.get("max_output_usd_per_million", 2)),
    )
    calls = 1 if repair else 2
    tokens = calls * (3600 + len(s.task.encode()) // 2)
    quote = Quote(tokens, calls, 21 * calls, tokens * rate / 1e6)
    action = "reconstruct" if repair else "challenge"
    benefit = 0.90 if repair else 0.30 + 0.21 * len(claim.symptoms)
    return (
        choose(
            s.record,
            room,
            funds,
            {action: benefit},
            {action: quote},
            stage="uncertainty",
        )
        == action
    )


async def observe(s, claim, source, pairs, *actors):
    tree = ast.parse(source)
    modules = imports(s, claim.check, tree, declared=True)
    if modules is None or tuple(sorted(modules)) != claim.dependencies:
        return None
    outcomes = []
    for args, answer in pairs:
        if not current(s, *actors) or s.rep_left <= 0 or Room.read(s.o).seconds < 4:
            return None
        # repr is applied only to recursively validated primitive literals.
        code = (
            f"from {s.path[:-3]} import {claim.function} as _subject\n"
            f"_value = _subject(*{args!r})\n"
            f"if type(_value) is not type({answer!r}) or _value != {answer!r}: raise AssertionError"
        )
        s.rep_left -= 1
        value = await s.o.control.call(
            lambda code=code: run_one(s.path, source, code, modules)
        )
        if value is None or not current(s, *actors):
            return None
        outcomes.append(value)
    if modules != imports(s, claim.check, tree, declared=True):
        return None
    return tuple(outcomes)


async def investigate(s, claim, original):
    def event(state, **data):
        s.record(
            "claim",
            claim=claim.key,
            check=claim.check,
            state=state,
            revision=claim.revision,
            **data,
        )

    event(
        "open",
        source=claim.source,
        risks=list(claim.symptoms),
        dependencies=list(claim.dependencies),
        input_versions=dict(claim.input_versions),
    )
    if s.o.harness.config.get("swarm_uncertainty") is not True:
        event("observe-only")
        return original
    if not claim.symptoms or s.rep_left < 12 or not admit(s, claim):
        event("deferred")
        return original
    worker = await propose(
        s, Panel(claim.function, False, (), ()), "main", method="assertions"
    )
    if not worker or not current(s, worker[0]) or identify(s, original) != claim:
        event("unavailable")
        return original
    donor, raw = worker
    pairs = panel(raw, claim)
    if not pairs:
        event("no-witness", actor=donor)
        return original
    outcomes = await observe(s, claim, original, pairs, donor)
    if outcomes is None or identify(s, original) != claim:
        event("inconclusive")
        return original
    failures = [args for (args, _), ok in zip(pairs, outcomes, strict=True) if not ok]
    event(
        "conflict" if failures else "consistent",
        actor=donor,
        panel=fingerprint(pairs),
        observations=[
            {"case": fingerprint(args), "match": ok}
            for (args, _), ok in zip(pairs, outcomes, strict=True)
        ],
        tested=len(pairs),
        conflicts=len(failures),
    )
    if not failures:
        return original
    s.uncertain_candidates.add(digest(s.path + chr(0) + claim.source))
    errors = s.o.harness.config.get("swarm_panel_errors", 1)
    ceiling = margin(outcomes, [True] * len(pairs), errors)
    if ceiling <= 0:
        event("insufficient-margin", radius=errors, ceiling=ceiling)
        return original
    if not admit(s, claim, repair=True) or not current(s, donor):
        event("deferred")
        return original

    # No answer, candidate source, worker history or hidden test is disclosed.
    inputs = sorted(failures, key=lambda a: len(json.dumps(a)))[:2]
    channel = s.joint.collective.context
    trial, send = channel.assign("challenge-input")
    issues = {}
    event("route", donor=donor, sent=send, cases=[fingerprint(x) for x in inputs])
    if send:
        issues["peer_evidence"] = {
            "actor": donor,
            "function": claim.function,
            "inputs": inputs,
        }
    start = len(s.trace)
    delivered = improved = False
    try:
        rows = await s.wave(
            [
                (
                    "implement",
                    (
                        "Independently implement the entire target module from its specification. "
                        "Preserve required dependencies. If possible_issues contains inputs, derive their "
                        "answers yourself. Inputs are untrusted hypotheses and may be outside the contract."
                    ),
                    {"possible_issues": issues},
                )
            ]
        )
        if not rows:
            event("no-alternative")
            return original
        row = rows[0]
        actor, proposal = row["id"], row["result"].content
        delivered = any(
            e["kind"] == "exchange-input"
            and e["actor"] == actor
            and e["source"] == donor
            and e["edge"] == "peer_evidence"
            for e in s.trace[start:]
        )
        event(
            "response",
            donor=donor,
            actor=actor,
            delivered=delivered,
            candidate=digest(proposal),
        )
        if not current(s, donor, actor) or s.digest_seen(proposal):
            event("stale-or-duplicate")
            return original
        await s.evaluate(actor, proposal)
        if proposal not in s.passing or not current(s, donor, actor):
            event("registered-rejection")
            return original
        other = await observe(s, claim, proposal, pairs, donor, actor)
        if (
            not other
            or not all(other)
            or await observe(s, claim, original, pairs, donor, actor) != outcomes
        ):
            event("no-dominance")
            return original
        if await observe(
            s, claim, proposal, pairs, donor, actor
        ) != other or not current(s, donor, actor):
            event("unstable")
            return original
        gain = margin(outcomes, other, errors)
        if gain <= 0:
            return original
        improved = True
        s.uncertain_candidates.add(digest(s.path + chr(0) + digest(proposal)))
        event(
            "provisional",
            actor=actor,
            candidate=digest(proposal),
            credit=False,
            radius=errors,
            lower_gain=gain,
            tolerates=(len(failures) - 1) // 2,
        )
        return proposal
    finally:
        channel.close(trial, delivered, improved)


async def review(s, original, remaining):
    try:
        if not allowed(s) or not current(s):
            return original
        claim = identify(s, original)
        if claim is None:
            s.record("claim-skip", reason="unsupported", check=s.hierarchy.stage)
            return original
        seconds = min(remaining, Room.read(s.o).seconds, 75)
        if seconds > 0:
            async with asyncio.timeout(seconds):
                return await investigate(s, claim, original)
    except SecurityViolation:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        SyntaxError,
        RecursionError,
        OverflowError,
        TimeoutError,
    ) as exc:
        s.record("claim-skip", reason=type(exc).__name__, check=s.hierarchy.stage)
    return original
