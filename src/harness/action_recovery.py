"""Optional normalization and fair verification for independent components."""

import ast
from collections import Counter

from .actions import Rule, _matches, _parse
from .swarm import Issue


def normalize_reply(fact, pattern, source, answer):
    """Infer aliases from one source match only. Never infer a new operation."""
    try:
        return Rule.parse(fact, pattern, answer).replacement
    except ValueError:
        pass
    if not isinstance(answer, str) or "=>" in answer or len(source.encode()) > 16000:
        return None
    try:
        left = _parse(pattern)
        expr = _parse(answer)
        tree = ast.parse(source)
        bindings = []
        for node in ast.walk(tree):
            aliases = {}
            if isinstance(node, ast.expr) and _matches(left, node, aliases):
                bindings.append(aliases)
        if len(bindings) != 1:
            return None
        bound = bindings[0]
        if not bound or not all(isinstance(v, ast.Name) for v in bound.values()):
            return None
        inverse = {v.id: k for k, v in bound.items()}
        if len(inverse) != len(bound) or set(inverse) & {"math", "int", "X", "Y"}:
            return None
        names = [node for node in ast.walk(expr) if isinstance(node, ast.Name)]
        if any(node.id in {"X", "Y"} for node in names):
            return None
        for node in names:
            node.id = inverse.get(node.id, node.id)
        return Rule.parse(fact, pattern, ast.unparse(expr)).replacement
    except (ValueError, SyntaxError, RecursionError):
        return None


def independent_verifier(swarm, probes, check, integrate):
    """Checks are pure and keyed by immutable refs. Only integrate releases.

    A probe is a trusted public ID. The caller asserts component independence.
    A replay reconstructs the visit counts from existing Swarm check events.
    """
    if set(probes) != set(swarm.state) or any(not p for p in probes.values()):
        raise ValueError("one public probe per component")
    if swarm.experience and any(
        s.needs for s in swarm.experience.spec.interfaces.values()
    ):
        raise ValueError("dependent components require a dependency-aware verifier")
    cache = {}

    def verify(state):
        visits = Counter(
            e[2].scope[0]
            for e in swarm.events
            if e[0] == "check" and isinstance(e[2], Issue) and len(e[2].scope) == 1
        )
        for k in sorted(state, key=lambda k: visits[k]):
            key = (k, state[k])
            if key not in cache:
                verdict = check(k, state[k], probes[k])
                if type(verdict) is not bool:
                    return None
                cache[key] = verdict
            if not cache[key]:
                return Issue((k,), "public " + k, counterexample=probes[k])
        return integrate(state)

    return verify
