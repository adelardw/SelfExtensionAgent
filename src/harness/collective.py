"""A task-local controller for the existing verified allocation loop.

The planner sees contracts and external receipts. No transcripts, permissions,
or candidate code are loaded from its durable preference store.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass, replace

from src.coding.context import memory_items, memory_update
from src.coding.swarm_components import _parse

from .actions import Rule, rewrite
from .recovery import fingerprint

MODES = ("implement", "repair", "reason", "review")
LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class Bid:
    target: str
    role: str
    effort: str
    cost: int
    gain: int


def choose(groups, slots, allowance):
    """Multiple-choice knapsack. At most one profile per target. Skip is legal."""
    if min(slots, allowance) < 0:
        raise ValueError("negative capacity")
    table = {(0, 0): (0, ())}
    seen = set()
    for group in groups:
        if not group:
            continue
        target = group[0].target
        if target in seen or any(b.target != target or b.cost < 1 for b in group):
            raise ValueError("invalid alternatives")
        seen.add(target)
        next_table = table.copy()
        for (n, c), (value, plan) in table.items():
            if n == slots:
                continue
            for b in group:
                key = n + 1, c + b.cost
                if key[1] > allowance:
                    continue
                if key not in next_table or next_table[key][0] < value + b.gain:
                    next_table[key] = (value + b.gain, plan + (b,))
        table = next_table
    key = max(table, key=lambda k: (table[k][0], -k[1], -k[0]))
    return table[key]


def infer(old, new):
    """Extract a tiny pure rewrite from one verified single-function improvement."""

    def pattern(s):
        node = ast.parse(s).body
        if len(node) != 1 or not isinstance(node[0], ast.FunctionDef):
            return None
        fn = node[0]
        if (
            len(fn.body) != 1
            or not isinstance(fn.body[0], ast.Return)
            or not 1 <= len(fn.args.args) <= 2
            or fn.decorator_list
            or fn.args.defaults
            or fn.args.kwonlyargs
            or fn.args.posonlyargs
            or fn.args.kwarg
            or fn.args.vararg
        ):
            return None
        names = {a.arg: key for a, key in zip(fn.args.args, "XY", strict=False)}
        expr = fn.body[0].value
        if not expr:
            return None
        for n in ast.walk(expr):
            if isinstance(n, ast.Name):
                if n.id not in names:
                    return None
                n.id = names[n.id]
        return fn.name, tuple(names), ast.unparse(expr)

    try:
        a, b = pattern(old), pattern(new)
        if a and b and a[:2] == b[:2]:
            return Rule.parse("local", a[2], b[2])
    except (ValueError, SyntaxError, RecursionError, TypeError):
        pass
    return None


class Preferences:
    """Small, bounded, scoped priors only. No cached success can authorize release."""

    def __init__(self, path, scope):
        self.path, self.scope = path, scope
        self.bias = Counter()
        self.offline = False
        if path is None:
            return
        try:
            for row in self.read():
                if row["id"] == scope:
                    self.bias.update(row["bias"])
        except (ValueError, OSError, RecursionError):
            self.offline = True

    def read(self):
        if self.path.resolve() != self.path:
            raise ValueError("unsafe memory path")
        rows = memory_items(self.path, strict=True)
        allowed = {m + "/" + e for m in MODES for e in LEVELS}
        for row in rows:
            if (
                set(row) != {"id", "bias"}
                or not re.fullmatch("[0-9a-f]{64}", row["id"])
                or not isinstance(row.get("bias"), dict)
                or not row["bias"].keys() <= allowed
                or any(type(v) != int or abs(v) > 4 for v in row["bias"].values())
            ):
                raise ValueError("invalid profile")
        if len(rows) > 64 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("invalid history")
        return rows

    def update(self, delta):
        if not delta:
            return
        if self.path is None or self.offline:
            for k, v in delta.items():
                self.bias[k] = max(-4, min(4, self.bias[k] + v))
            return
        from src.coding.harness import _atomic

        try:
            if self.path.resolve() != self.path:
                raise ValueError("unsafe memory path")
            with memory_update(self.path):
                rows = self.read()
                bias = Counter(
                    next((r["bias"] for r in rows if r["id"] == self.scope), {})
                )
                bias.update(delta)
                rows = [r for r in rows if r["id"] != self.scope][-63:]
                rows.append(
                    {
                        "id": self.scope,
                        "bias": {k: max(-4, min(4, v)) for k, v in bias.items()},
                    }
                )
                _atomic(self.path, json.dumps(rows))
                self.bias = Counter(rows[-1]["bias"])
        except (ValueError, OSError, RecursionError):
            self.offline = True


class Collective:
    def __init__(self, units, events, preferences=None):
        self.units = {u.name: u for u in units}
        self.events = events
        self.pref = preferences or Preferences(None, "")
        self.last = {}
        self.notes = {}
        self.losses = Counter()
        self.trials = Counter()
        self.tools = {}
        self.banned = set()
        self.local_left = 3
        self.misses = set()
        self.round = 0

    def plan(self, pending, jobs, budget, reset=False, *, limit=None):
        self.round += 1
        groups = []
        for u, job in zip(pending, jobs, strict=True):
            i = u.name
            failures = self.losses[i]
            desired = job.role
            if not reset and failures:
                desired = ("reason", "review", "repair")[(failures - 1) % 3]
            if i in self.misses:
                desired = "repair"
            target = 0 if i in self.misses else min(2, failures + int(bool(u.needs)))
            bids = []
            for role in MODES:
                for level, effort in enumerate(LEVELS):
                    key = role + "/" + effort
                    gain = (
                        12
                        + int(i in self.misses) * 5
                        + int(role == desired) * 6
                        + int(role == job.role) * 2
                    )
                    gain += (
                        self.pref.bias[key]
                        - 3 * abs(level - target)
                        - min(6, self.trials[i, key] * 2)
                    )
                    gain -= min(14, 3 * failures)
                    if reset and role != "reason":
                        continue
                    bids.append(Bid(i, role, effort, level + 1, gain))
            groups.append(bids)
        slots = min(len(jobs) if limit is None else limit, len(jobs), budget - 1)
        allowance = min(3 * slots, budget - 1)
        value, plan = choose(groups, slots, allowance)
        self.events.append(
            {
                "kind": "allocation",
                "round": self.round,
                "slots": slots,
                "allowance": allowance,
                "score": value,
                "targets": [b.target for b in plan],
                "cost": sum(b.cost for b in plan),
            }
        )
        return plan

    def prepare(self, pending, jobs, plan, base, passed):
        chosen = {b.target: b for b in plan}
        out = []
        for u, job in zip(pending, jobs, strict=True):
            b = chosen.get(u.name)
            if not b:
                continue
            ctx = job.context
            issues = ctx["possible_issues"]
            if "interfaces" in ctx:
                ctx["interfaces"] = {
                    n: s
                    for n, s in ctx["interfaces"].items()
                    if n == u.name or n in u.needs
                }
            shared = []
            for name in u.needs:
                note = self.notes.get(name)
                if note and note[0] == fingerprint(base) and note[2] <= passed:
                    shared.append({"unit": name, "gained": sorted(note[2])[:3]})
                    self.events.append(
                        {
                            "kind": "horizontal",
                            "sender": note[1],
                            "target": u.name,
                            "unit": name,
                        }
                    )
                    if len(shared) == 3:
                        break
            if shared:
                issues["dependency_evidence"] = shared
            if b.role == "reason":
                ctx.pop("draft", None)
            instruction = (
                job.instruction
                + " "
                + {
                    "reason": "Derive from invariants without assuming the previous implementation.",
                    "review": "Test a counterexample mentally and return the corrected implementation.",
                    "repair": "Preserve each verified interface.",
                    "implement": "Keep the implementation direct.",
                }[b.role]
            )
            out.append(
                (u, replace(job, role=b.role, effort=b.effort, instruction=instruction))
            )
        return out

    def routes(self, group, parent, level, depth, capacity, reset):
        routes = []
        for u in group:
            dependency = next(
                (self.last[n] for n in u.needs if n in self.notes and n in self.last),
                None,
            )
            candidate = (
                "main"
                if reset or u.name in self.misses
                else self.last.get(u.name, dependency or parent)
            )
            if (
                candidate not in level
                or level[candidate] >= depth
                or capacity(candidate) <= routes.count(candidate)
            ):
                candidate = "main"
            routes.append(candidate)
        return routes or ["main"]

    def complete(self, group, jobs, replies, parents):
        for u, j, row, parent in zip(group, jobs, replies, parents, strict=True):
            self.trials[u.name, j.role + "/" + j.effort] += 1
            if row and row[1].strip():
                self.last[u.name] = row[0]
                self.misses.discard(u.name)
                self.events.append(
                    {
                        "kind": "vertical",
                        "parent": parent,
                        "actor": row[0],
                        "target": u.name,
                        "role": j.role,
                        "effort": j.effort,
                    }
                )
            else:
                self.misses.add(u.name)
                self.last.pop(u.name, None)
                self.events.append(
                    {"kind": "recover", "target": u.name, "reason": "unavailable"}
                )

    def observe(self, group, jobs, old, edits, seen, proof):
        delta = Counter()
        for u, j in zip(group, jobs, strict=True):
            name = u.name
            ev = seen.get(edits.get(name))
            if not ev:
                if name not in self.misses and name not in edits:
                    self.losses[name] += 1
                continue
            gain = ev.passed - old.passed
            lost = old.passed - ev.passed
            key = j.role + "/" + j.effort
            if lost or not gain:
                self.losses[name] += 1
                delta[key] -= 2 if lost else 1
                continue
            self.losses[name] = 0
            delta[key] += 1
            self.notes[name] = (edits[name], self.last[name], gain)
            if proof or len(self.tools) >= 4:
                continue
            try:
                a = _parse("", old.candidate.source)
                b = _parse("", ev.candidate.source)
                rule = (
                    infer(a.lines[name], b.lines[name])
                    if a and b and name in a.lines and name in b.lines
                    else None
                )
            except (ValueError, TypeError, SyntaxError, RecursionError):
                continue
            if rule and rule.id not in self.banned:
                self.tools[rule.id] = (name, rule)
                self.events.append({"kind": "derive", "unit": name, "tool": rule.id})
        self.pref.update(delta)
        if delta:
            self.events.append(
                {
                    "kind": "feedback",
                    "changes": dict(delta),
                    "offline": self.pref.offline,
                }
            )

    async def reuse(self, base, check, graft, current, regressions):
        if not self.tools or not self.local_left:
            return base
        for key, (owner, rule) in list(self.tools.items()):
            if key in self.banned:
                continue
            try:
                module = _parse("", base.candidate.source)
            except (ValueError, TypeError, SyntaxError, RecursionError):
                return base
            if not module:
                return base
            for name, src in module.lines.items():
                if not self.local_left or not current():
                    return base
                if name == owner or name not in self.units:
                    continue
                patch = rewrite(rule, src)
                text = patch and graft(base.candidate.source, patch, name)
                if not text:
                    continue
                self.local_left -= 1
                ev = await check(text, base.candidate.actor)
                if not current():
                    return base
                accept = bool(
                    ev
                    and base.passed <= ev.passed
                    and (ev.candidate.passed or base.passed < ev.passed)
                )
                if accept and await regressions(text, current) != ():
                    accept = False
                    self.events.append(
                        {"kind": "withheld", "digest": fingerprint(text)}
                    )
                if not current():
                    return base
                self.events.append(
                    {"kind": "reuse", "unit": name, "tool": key, "accepted": accept}
                )
                if not accept:
                    self.banned.add(key)
                    break
                return ev
        return base
