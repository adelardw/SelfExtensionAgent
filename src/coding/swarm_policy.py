"""Frozen, cost-sensitive worker portfolios. No prompts, weights or writes from the workspace."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROLES = ("repair", "reason", "implement")
FAMILIES = ("general", "prediction", "proof")
ACTIONS = ("compose", "contract", "repair")
MODEL = "qwen/qwen3.5-9b"


@dataclass(frozen=True)
class Portfolio:
    waves: tuple[tuple[str, ...], ...]
    follow: tuple[str, ...]
    support: int

    def next_wave(self, used, slots):
        for wave in self.waves:
            available = tuple(role for role in wave if role not in used)
            if available:
                return available[: max(0, slots)]
        return ()


def decode(profile):
    if (
        profile.get("model") != MODEL
        or profile.get("version") != 1
        or set(profile["policies"]) != set(FAMILIES)
    ):
        raise ValueError("Unknown portfolio profile")
    result = {}
    for family, entry in profile["policies"].items():
        waves = tuple(tuple(w) for w in entry["waves"])
        roles = [r for w in waves for r in w]
        follow = tuple(entry["follow"])
        count = entry["support"]
        if (
            len(roles) != len(set(roles))
            or set(roles) - set(ROLES)
            or not all(waves)
            or len(follow) != len(set(follow))
            or set(follow) - set(ACTIONS)
            or type(count) is not int
            or count < 1
        ):
            raise ValueError("Invalid worker portfolio")
        result[family] = Portfolio(waves, follow, count)
    return result


@lru_cache(maxsize=1)
def _load():
    path = Path(__file__).with_name("swarm_portfolio.json")
    return decode(json.loads(path.read_bytes()))


def portfolio(config, family):
    if (
        config.get("swarm_policy") != "evolved"
        or config.get("backend") != "openrouter"
        or config.get("model") != MODEL
    ):
        return None
    return _load().get(family)


def contract(source, failure, label):
    """Select a uniquely implicated function. Never put its old body into the prompt."""
    import ast

    from .swarm_components import _parse, repair_focus

    hint = repair_focus(source, failure + " " + label)
    if not hint or len(hint["suspect"]) != 1:
        return None
    module = _parse("", source)
    name = hint["suspect"][0]
    interfaces = {}
    try:
        for key in [name, *hint["direct_inputs"]]:
            interfaces[key] = ast.unparse(module.definitions[key].args)
    except (ValueError, TypeError, RecursionError):
        return None
    if len(json.dumps(interfaces)) > 1200:
        return None
    return {"target_function": name, "interfaces": interfaces}


def graft(source, reply, name):
    """Retain exactly one compatible function even when the answer repeats peers."""
    import ast

    from .swarm_components import _join, _parse

    try:
        base = _parse("", source)
        if not base or name not in base.definitions or len(reply.encode()) > 16000:
            return None
        tree = ast.parse(reply)
        if not tree.body or any(not isinstance(n, ast.FunctionDef) for n in tree.body):
            return None
        if len(tree.body) == 1:
            if tree.body[0].name != name:
                return None
            peer = next(k for k in base.definitions if k != name)
            reply += f"\n\ndef {peer}(): pass\n"
        donor = _parse("", reply)
        if (
            not donor
            or name not in donor.definitions
            or donor.definitions.keys() - base.definitions.keys()
            or ast.dump(donor.definitions[name]) == ast.dump(base.definitions[name])
        ):
            return None
        return _join(base, donor, (name,))
    except (ValueError, TypeError, RecursionError, SyntaxError, KeyError):
        return None
