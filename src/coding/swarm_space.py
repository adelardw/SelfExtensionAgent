"""Finite actions over prompt, evidence, tool scope and inference effort.

The controller sees public outcomes only. No weights, auxiliary model, history
of solved tasks or task IDs enter the rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

from .allocation import family
from .coordination import terms
from .swarm_feedback import Offer, size
from .swarm_policy import contract


def configure(config):
    """Keep operator ceilings and backend, forbid auxiliary inference services."""
    o = config.get("orchestration", {})
    return dict(
        config,
        swarm_search="adaptive",
        adaptive_tools=True,
        context_policy="adaptive",
        learn=False,
        supervisor_review=False,
        navigation={"backend": "lexical"},
        orchestration=dict(
            o, same_model=True, decision={"max_calls": 0}, critic={"enabled": False}
        ),
    )


@dataclass(frozen=True)
class Route:
    name: str
    prompt: str
    effort: str
    # Fraction of the configured soft target. Protected evidence can exceed it.
    quarters: int
    hide: tuple[str, ...] = ()


ROUTES = {
    r.name: r
    for r in (
        Route(
            "close",
            "Report only verified outcomes and remaining limits.",
            "low",
            1,
            ("compute", "research"),
        ),
        Route(
            "check",
            "Check the changed result against its original contract.",
            "low",
            2,
            ("research",),
        ),
        Route(
            "bind",
            "Locate the actual declaration and match names, imports, arguments and types.",
            "low",
            4,
            ("research",),
        ),
        Route(
            "local",
            "Fix the first diagnostic at its source. Preserve working interfaces.",
            "low",
            3,
            ("research",),
        ),
        Route(
            "proof",
            "Work backwards from the goal. Match exact local signatures, named binders and explicit arguments. Stop once all goals close.",
            "medium",
            4,
            ("research",),
        ),
        Route(
            "measure",
            "Verify data shapes, units, labels and evaluation first. Change the estimator if the metric stalls.",
            "medium",
            4,
        ),
        Route(
            "contrast",
            "Find a counterexample to the current approach. Change one assumption and check the result.",
            "medium",
            4,
        ),
        Route(
            "derive",
            "Derive a simple solution directly from the contract. Check an adversarial boundary.",
            "medium",
            3,
        ),
        Route(
            "explore",
            "Identify the smallest missing fact. Reuse checked dependencies before exploring.",
            "auto",
            3,
        ),
    )
}


def diagnose(domain, message):
    if re.search(
        r"SyntaxError|IndentationError|unexpected token|invalid syntax|no goals to be solved",
        message,
        re.IGNORECASE,
    ):
        return "local"
    if re.search(
        r"ImportError|ModuleNotFoundError|NameError|AttributeError|unknown identifier|unknown constant",
        message,
        re.IGNORECASE,
    ):
        return "bind"
    if domain == "proof":
        return "proof"
    if domain == "prediction":
        return "measure"
    return "contrast"


def route(packet):
    problem = packet.get("active_failure") or {}
    kind = family(packet.get("task", ""))
    if problem.get("status") == "observed_failure":
        name = diagnose(kind, str(problem.get("output", "")))
    elif packet.get("verified") and not any(
        packet.get(k)
        for k in (
            "missing_checks",
            "pending_proposals",
            "completion_blockers",
            "failed_checks",
            "human_action",
        )
    ):
        name = "close"
    elif problem.get("source_changed_since_failure") or packet.get("phase") == "verify":
        name = "check"
    elif packet.get("phase") == "research":
        name = "explore"
    else:
        name = {"proof": "proof", "prediction": "measure"}.get(kind, "explore")
    return ROUTES[name]


def turn(config, packet, continuation):
    if config.get("swarm_policy") != "space":
        return None
    r = route(packet)
    target = int(config.get("context_target_bytes", 8000))
    continuation.target = max(1024, target * r.quarters // 4)
    counts = continuation.metrics.setdefault("routes", {})
    counts[r.name] = counts.get(r.name, 0) + 1
    return r


def menu(packet, tools, hidden, groups):
    """Only withdraw optional, discoverable tools. Retain explicitly requested groups."""
    if "context" not in tools or packet.get("human_action"):
        return
    for group in route(packet).hide:
        removable = tools & groups[group] - {"make_tool", "use_tool"}
        if removable:
            hidden[group] = sorted(removable | set(hidden.get(group, ())))
            tools.difference_update(removable)


def proposals(s, actor, draft, error, advanced, fresh):
    """Finite prompt grammar. Prefer grounded edits, then independent attempts."""
    kind = diagnose(s.family, error)
    # A long prior answer or an identical failure makes a blind restart cheaper.
    same = sum(msg.strip() == error.strip() for _, _, msg in s.failed)
    if error and same <= 2 and (advanced or fresh):
        yield Offer(
            "repair",
            17 if same == 1 else 11,
            {"draft": draft, "failure": error},
            ROUTES[kind].prompt,
        )
    if not s.expected and s.path.endswith(".py"):
        focus = contract(draft, error, s.checks[s.progress[actor][0]])
        if focus:
            yield Offer(
                "implement",
                10,
                focus,
                "Implement only the target function from its signature and the public contract.",
            )
    independent = {"proof": "proof", "prediction": "measure"}.get(s.family, "derive")
    yield Offer("reason", 10, {}, ROUTES[independent].prompt)
    yield Offer(
        "implement",
        8,
        {},
        "Start independently. Use the smallest reliable public primitives. Check all preconditions.",
    )


def packet_for(s, role, payload, available):
    """Reserve intact evidence for the next operation, then rank atomic optional fields."""
    required = {
        "task",
        "target",
        "replacement_region",
        "target_function",
        "interfaces",
        "possible_issues",
        "numerics",
    }
    if role in {"repair", "review"}:
        required.add("draft")
    if role == "repair":
        required.add("failure")
    result = {k: v for k, v in payload.items() if k in required}
    order = ["api", "excerpts", "swarm_graph", "observed_definitions", "reference"]
    if s.family == "proof":
        order = ["excerpts", "reference", "swarm_graph"]
    elif role == "repair" and diagnose(s.family, payload.get("failure", "")) == "bind":
        order = ["observed_definitions", "api", "excerpts", "swarm_graph", "reference"]
    if role in {"review", "repair"}:
        order.append("untrusted_examples")
    # UTF-8 bytes before provider packing. Grow only when there is headroom.
    limit = size(result) + max(0, min(3600, available // 3))
    # Exact search over at most six channels. Reward relevant identifiers once,
    # including overlaps between channels. Account for JSON keys and separators.
    focus = terms(str(result.get("failure", "")) + " " + str(result.get("task", "")))
    covered = terms(str(result))
    channels = {}
    for i, key in enumerate(order):
        if not payload.get(key):
            continue
        extra = size({**result, key: payload[key]}) - size(result)
        if extra > limit - size(result):
            continue
        words = terms(str(payload[key])) - covered
        # Ground the topic in the task and diagnostic even if the request itself
        # is mandatory. Novel tokens count only for distinguishing alternatives.
        hits = terms(str(payload[key])) & focus
        channels[key] = (extra, 7 - i, hits, words)

    def utility(keys):
        cost = sum(channels[k][0] for k in keys)
        hits = set().union(*(channels[k][2] for k in keys))
        novelty = set().union(*(channels[k][3] for k in keys))
        return (
            sum(channels[k][1] for k in keys)
            + min(12, len(hits))
            + min(4, len(novelty) // 8)
            - cost // 384,
            -cost,
        )

    candidates = (
        keys
        for n in range(len(channels) + 1)
        for keys in combinations(channels, n)
        if sum(channels[k][0] for k in keys) <= limit - size(result)
    )
    best = max(candidates, key=utility)
    return {**result, **{k: payload[k] for k in best}}


def inference(s, role, data):
    if role == "repair":
        name = diagnose(s.family, data["failure"])
    elif role == "implement":
        name = "local"
    else:
        name = {"proof": "proof", "prediction": "measure"}.get(s.family, "derive")
    # An earlier truncated answer consumes budget, but carries no usable content.
    return "low" if s.truncated else ROUTES[name].effort


def proof_neighbors(source, error):
    """Try local simplifications on *tactic bodies only*. Keep the theorem fixed."""
    from .swarm_evidence import indent_proof

    body = indent_proof(source)
    if body != source:
        yield body
    lines = body.rstrip().splitlines()
    if len(lines) < 2:
        return
    if "no goals to be solved" in error.lower():
        yield "\n".join(lines[:-1]) + "\n"
        if "simp argument is unused" in error.lower():
            for i, line in enumerate(lines[:-1]):
                if re.fullmatch(r"\s*simp only \[.*\]\s*", line):
                    yield "\n".join(lines[:i] + lines[i + 1 : -1]) + "\n"
    if "no goals" in error.lower() or "unsolved goals" in error.lower():
        return
    # Last tactic may refer to a missing rewrite or a local name. Ask the kernel.
    if "error:" in error.lower() and lines[-1].strip() not in (
        "assumption",
        "simp_all",
    ):
        yield (
            "\n".join(lines[:-1] + [re.match(r" *", lines[-1])[0] + "simp_all"]) + "\n"
        )
