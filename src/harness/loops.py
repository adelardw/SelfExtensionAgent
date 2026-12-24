"""Opt-in cooperative search on checked Python components.

The caller supplies immutable public contracts, an isolated verifier and a
budgeted proposal provider. No tools, execution, persistence or network here.
"""

from __future__ import annotations

import ast
import asyncio
import keyword
from dataclasses import dataclass
from itertools import islice, product

from src.coding.obligations import digest
from src.coding.swarm_components import _references, components
from src.security.sensitive import guard_text


@dataclass(frozen=True)
class Request:
    role: str
    targets: tuple[str, ...]
    parent: str
    context: str
    actor: str


@dataclass(frozen=True)
class Unit:
    name: str
    body: str
    deps: tuple[str, ...]
    actor: str

    @property
    def key(self):
        return digest(self.body)


def extract(text, actor, targets, names):
    """Split top-level functions. Never execute, inspect or import a candidate."""
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 16000:
        return {}
    guard_text(text)
    try:
        tree = ast.parse(text)
        if sum(1 for _ in ast.walk(tree)) > 3000:
            return {}
        units = {}
        for node in tree.body:
            if (
                not isinstance(node, ast.FunctionDef)
                or node.name not in names
                or node.decorator_list
                or node.name in units
            ):
                return {}
            # Defaults and annotations could execute before all peers are defined.
            args = node.args
            if (
                node.returns
                or args.defaults
                or any(args.kw_defaults)
                or getattr(node, "type_params", ())
                or any(a.annotation for a in ast.walk(args) if isinstance(a, ast.arg))
            ):
                return {}
            deps = tuple(sorted((set(_references(node)) & set(names)) - {node.name}))
            units[node.name] = Unit(node.name, ast.unparse(node), deps, actor)
        return {k: units[k] for k in targets if k in units}
    except (SyntaxError, TypeError, ValueError, RecursionError):
        return {}


def closure(row, root):
    seen = set()
    todo = [root]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        if key not in row:
            return None
        seen.add(key)
        todo.extend(row[key].deps)
    return tuple(sorted(seen))


def render(row, names):
    return "\n\n".join(row[k].body for k in names) + "\n"


class LoopSwarm:
    """One epoch per instance. Verifier returns True, False or inconclusive None."""

    def __init__(
        self,
        names,
        verify,
        propose,
        *,
        calls=4,
        checks=24,
        mode="selective",
        current=lambda: True,
    ):
        self.names = tuple(names)
        if (
            not 2 <= len(self.names) <= 12
            or len(set(self.names)) != len(self.names)
            or any(
                not isinstance(k, str)
                or not k.isidentifier()
                or keyword.iskeyword(k)
                or k.startswith("_")
                for k in self.names
            )
        ):
            raise ValueError("Expected distinct public functions")
        if mode not in {"solo", "flat", "broadcast", "selective", "pool"}:
            raise ValueError("Unknown topology")
        if (
            type(calls) is not int
            or type(checks) is not int
            or not (2 <= calls <= 12 and 2 <= checks <= 256)
        ):
            raise ValueError("Bounded budgets required")
        self.mode, self.current = mode, current
        self.propose, self.verify = propose, verify
        self.left, self.limit = calls, checks
        self.events = []
        self.pool = {k: {} for k in self.names}
        self.cache = {}
        self.originals = []
        self.bundles = []
        self.used = False
        self.spent = 0
        self.sequence = 0
        self.invalid = False

    async def ask(self, role, targets, parent="root", context=""):
        if self.left < 1 or not self.current() or self.invalid:
            return {}
        self.sequence += 1
        actor = f"node-{self.sequence}"
        self.left -= 1
        guard_text(context)
        event = {
            "kind": "ask",
            "actor": actor,
            "role": role,
            "parent": parent,
            "targets": list(targets),
            "bytes": len(context.encode()),
            "packet": digest(context),
        }
        self.events.append(event)
        text = await self.propose(Request(role, tuple(targets), parent, context, actor))
        if not self.current():
            self.invalid = True
            return {}
        units = extract(text, actor, targets, self.names)
        event["units"] = {k: u.key for k, u in units.items()}
        return units

    async def check(self, label, row):
        if self.invalid or not self.current():
            self.invalid = True
            return None
        scope = closure(row, label) if label else self.names
        if not scope or not set(scope) <= row.keys():
            return False
        key = (label, tuple((k, row[k].key) for k in scope))
        if key in self.cache:
            self.events.append(
                {
                    "kind": "reuse",
                    "check": label or "*",
                    "bindings": dict(key[1]),
                    "ok": self.cache[key],
                }
            )
            return self.cache[key]
        if self.spent >= self.limit - int(label is not None):
            return None
        self.spent += 1
        ok = await self.verify(label, render(row, scope))
        if type(ok) is not bool or not self.current():
            self.invalid = True
            return None
        self.cache[key] = ok
        self.events.append(
            {
                "kind": "verify",
                "check": label or "*",
                "bindings": dict(key[1]),
                "ok": ok,
            }
        )
        return ok

    def add(self, units):
        self.bundles.append({k: u.key for k, u in units.items()})
        for k, u in units.items():
            self.pool[k].setdefault(u.key, u)
        if len(units) == len(self.names):
            self.originals.append(units)

    def winner(self, row):
        if self.invalid or not self.current():
            return None
        self.events.append(
            {
                "kind": "return",
                "actors": {k: row[k].actor for k in self.names},
                "bindings": {k: row[k].key for k in self.names},
            }
        )
        return render(row, self.names)

    def candidates(self):
        # Search is explicitly bounded even when the version product is large.
        choices = [list(self.pool[k].values())[::-1] or [None] for k in self.names]

        for parts in islice(product(*choices), 512):
            row = {u.name: u for u in parts if u is not None}
            # A cycle is eligible only if a single worker provided the entire unit.
            edges = {
                name: set(row[name].deps) if name in row else set()
                for name in self.names
            }
            if all(
                len(group) == 1
                or any(
                    all(row[k].key == version.get(k) for k in group)
                    for version in self.bundles
                )
                for group in components(edges)
            ):
                yield row

    async def observe(self, rows):
        best = None
        top = None
        for row in rows:
            if self.invalid or not self.current():
                return None, None
            failed = []
            good = []
            for k in self.names:
                ok = await self.check(k, row)
                if ok is None or self.invalid:
                    return None, None
                (good if ok else failed).append(k)
            if not failed:
                if await self.check(None, row):
                    return self.winner(row), None
                if self.invalid:
                    return None, None
                # A joint failure is evidence about the entire assembly.
                failed = list(self.names)
                good = []
                return None, (row, good, failed, True)
            score = (len(good), len(row))
            if top is None or score > top:
                best = (row, good, failed, False)
                top = score
            if self.spent >= self.limit - 1:
                break
        return None, best

    def route(self, state):
        row, good, failed, joint = state
        edges = {k: set(row[k].deps) if k in row else set() for k in self.names}
        groups = components(edges)
        # Reopen an upstream failed SCC before its downstream consumers.
        focus = next(g for g in groups if set(g) & set(failed))
        if self.mode == "solo" or joint:
            focus = self.names
        inputs = sorted({d for k in focus for d in edges[k]} - set(focus))
        source = row.get(focus[0])
        parent = source.actor if source else "root"
        if self.mode == "selective" and not joint:
            context = "\n".join(
                f"def {k}({ast.unparse(ast.parse(row[k].body).body[0].args)})"
                for k in inputs
                if k in row
            )
        else:
            context = render(row, [k for k in self.names if k in row])
        context = (
            f"Failed checks: {', '.join(failed)}\nPassed: {', '.join(good)}\n" + context
        )
        self.events.append(
            {
                "kind": "observe",
                "failed": failed,
                "good": good,
                "focus": list(focus),
                "inputs": inputs,
                "bindings": {k: u.key for k, u in row.items()},
            }
        )
        return focus, parent, context

    async def run(self):
        if self.used:
            raise ValueError("Create a new epoch for changed inputs")
        self.used = True
        roles = ["implement", "reason", "boundary", "independent"]
        if self.mode == "solo":
            self.add(await self.ask("implement", self.names))
            if self.originals and await self.check(None, self.originals[-1]):
                return self.winner(self.originals[-1])
        else:
            first = 2 if self.mode not in {"flat", "pool"} else self.left
            async with asyncio.TaskGroup() as group:
                jobs = [
                    group.create_task(self.ask(roles[i % 4], self.names))
                    for i in range(first)
                ]
            initial = [j.result() for j in jobs]
            for row in initial:
                self.add(row)
            for row in self.originals:
                if await self.check(None, row):
                    return self.winner(row)
        if self.mode == "flat":
            return None
        while self.current() and not self.invalid:
            rows = (
                self.candidates()
                if self.mode != "solo"
                else [self.originals[-1] if self.originals else {}]
            )
            answer, state = await self.observe(rows)
            if (
                answer
                or not state
                or not self.left
                or self.spent >= self.limit - 1
                or self.invalid
            ):
                return answer
            focus, parent, context = self.route(state)
            # If no new information was produced, return to a whole-file search.
            repeated = any(
                e.get("packet") == digest(context) and e.get("targets") == list(focus)
                for e in self.events
            )
            if repeated and self.mode != "solo":
                proposal = await self.ask("boundary", self.names)
            else:
                proposal = await self.ask("repair", focus, parent, context)
            self.add(proposal)
            if len(proposal) == len(self.names) and await self.check(None, proposal):
                return self.winner(proposal)
        return None
