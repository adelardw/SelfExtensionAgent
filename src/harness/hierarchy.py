"""Small, revocable strategy hints for explicitly checked module graphs.

An edit preview nominates a candidate. Only a live receipt can lend it as
a session hint. A project hint additionally requires a checked integration
closure, all gates on the final revision, and intact receipts on recall.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from src.coding.context import memory_items, memory_update
from src.coding.obligations import digest

from .recovery import fingerprint

LIMIT = 96
ID = re.compile("[0-9a-f]{64}")
ACTIONS = ("repair", "independent", "pair")


def merge(rows, extra):
    """Union by event id. A conflicting duplicate invalidates the store."""
    unique = {}
    for row in [*rows, *extra]:
        if (
            not isinstance(row, dict)
            or set(row)
            != {"id", "stage", "assembly", "action", "edges", "genes", "problem"}
            or any(
                not isinstance(row[k], str) or not ID.fullmatch(row[k])
                for k in ("id", "stage", "assembly", "problem")
            )
            or row["id"] != fingerprint([row["stage"], row["assembly"]])
            or row["action"] not in ACTIONS
            or type(row["edges"]) is not int
            or not 0 <= row["edges"] <= 3
            or not isinstance(row["genes"], str)
            or not re.fullmatch("[01]{7}", row["genes"])
            or unique.setdefault(row["id"], row) != row
        ):
            raise ValueError("Invalid or conflicting strategy evidence")
    return list(unique.values())[-LIMIT:]


def integration(good, checks):
    """Find a receipt whose actual dependency closure covers all planned steps."""
    for key in sorted(checks):
        if closure(good, key) >= checks:
            return key
    return None


def closure(good, root):
    seen = set()
    todo = [root]
    while todo:
        key = todo.pop()
        if key not in good:
            return set()
        if key not in seen:
            seen.add(key)
            todo.extend(good[key]["needs"])
    return seen


class Hierarchy:
    def __init__(self, search, graph, mode):
        if mode not in ("local", "shared"):
            raise ValueError("Expected local or shared evolution")
        self.s, self.graph, self.mode = search, graph, mode
        self.stage = None
        self.worker_limit = None
        self.proposals = {}
        self.picks = {}
        self.hints = []
        self.store = None
        self.saved = []
        self.scope = fingerprint(
            [
                "independent-gate-v1",
                graph.plan,
                graph.checks,
                search.continual.profile.key,
            ]
        )
        if (
            mode == "shared"
            and graph.mode == "project"
            and search.continual.path
            and not graph.damaged
        ):
            p = graph.path.with_name("hierarchy-" + self.scope + ".json")
            try:
                self.saved = self.read(p)
                self.store = p
            except (OSError, ValueError, RecursionError):
                search.record("hierarchy-store-unavailable")

    @staticmethod
    def read(path):
        if path.resolve() != path or path.is_symlink():
            raise ValueError("Unsafe strategy store")
        rows = memory_items(path, strict=True)
        if len(rows) > LIMIT:
            raise ValueError("Oversized strategy store")
        return merge(rows, [])

    def valid(self):
        g = self.graph
        if g.damaged or self.s.o.control.version() or self.s.o.control.pending:
            return {}
        good = g.valid()
        return {
            key: n
            for key, n in good.items()
            if not any(self.s.disputed(p, h) for p, h in n["files"].items())
        }

    def receipts(self, good):
        g = self.graph
        out = {}
        for name, (
            path,
            sha,
            revision,
            genes,
            action,
            edges,
            problem,
        ) in self.proposals.items():
            stamp = g.observed.get(name)
            if not stamp or stamp[0] < revision + 1:
                continue
            n = good.get(stamp[1])
            if (
                n
                and closure(good, stamp[1])
                and n["name"] == name
                and n["files"].get(path) == sha
            ):
                out[n["id"]] = {
                    "stage": n["id"],
                    "genes": genes,
                    "action": action,
                    "edges": edges,
                    "problem": problem,
                }
        return out

    def reserve(self, name):
        """Protect one edit and check per missing output, final gates and finish.

        Main has already paid for the current edit. A live receipt does not
        waive rechecking the assembled tree. Never relax an operator floor.
        """
        budget = self.s.o.policy.budget
        if not budget.call_limit:
            return
        g = self.graph
        missing = sum(
            key != name and any(not g.ws.path(p).is_file() for p in spec["outputs"])
            for key, spec in g.plan.items()
        )
        remaining = 1 + 2 * missing + len(g.checks) + 1
        budget.call_floor = max(
            budget.call_floor,
            min(budget.call_limit, budget.main_calls + remaining),
        )
        # Leave at least one proposal for each later module when possible.
        available = min(budget.auxiliary_left, self.s.o.scheduler.remaining)
        share = (available + missing) // (missing + 1)
        self.worker_limit = budget.aux_calls + share
        self.s.record(
            "hierarchy-budget",
            check=name,
            future=missing,
            owner_floor=budget.call_floor,
            available=available,
            share=share,
        )

    def covers(self, good, key):
        """A separate required host gate must cover every current output."""
        g = self.graph
        gate = good.get(key)
        if (
            not gate
            or gate["name"] in g.plan
            or gate["name"] not in g.checks
            or gate["command"] != g.checks[gate["name"]]
            or gate["command"] in {g.checks[name] for name in g.plan}
        ):
            return False
        return all(
            path in gate["files"]
            for step in g.plan.values()
            for path in step["outputs"]
        )

    def begin(self, path, checks):
        g = self.graph
        self.stage = None
        self.worker_limit = None
        self.picks.clear()
        self.hints = []
        if (
            len(checks) != 1
            or g.damaged
            or self.s.o.control.version()
            or self.s.o.control.pending
            or not path.endswith(".py")
        ):
            return False
        name = next(iter(checks))
        if (
            name not in g.plan
            or g.plan[name]["outputs"] != [path]
            or g.checks[name] != digest(g.ws.checks.get(name))
            or g.target(path) != name
        ):
            return False
        self.reserve(name)
        self.stage = name
        self.proposals.pop(name, None)
        if self.mode == "shared":
            good = self.valid()
            active = self.receipts(good)
            # Multiple assemblies mentioning the same stage count once.
            assemblies = {}
            for row in self.saved:
                key = row["assembly"]
                if key not in assemblies:
                    ids = closure(good, key) if self.covers(good, key) else set()
                    # Full-tree checks list outputs as roots, not graph edges.
                    # Link earlier receipts only when their artifacts match.
                    if ids:
                        ids.update(self.covered_steps(good, key))
                    assemblies[key] = (
                        ids
                        if g.plan.keys() <= {good[i]["name"] for i in ids}
                        else set()
                    )
                if (
                    row["stage"] in assemblies[key]
                    and good[row["stage"]]["name"] != name
                ):
                    active.setdefault(row["stage"], row)
            self.hints = list(active.values())
        self.s.record(
            "hierarchy-stage", check=name, hints=len(self.hints), mode=self.mode
        )
        return True

    def covered_steps(self, good, gate):
        files = good[gate]["files"]
        return {
            key
            for key, n in good.items()
            if n["name"] in self.graph.plan
            and closure(good, key)
            and all(
                n["files"].get(p) == files.get(p) and p in files
                for p in self.graph.plan[n["name"]]["outputs"]
            )
        }

    def prior(self, category):
        rows = [r for r in self.hints if r["problem"] == fingerprint(category)]
        return Counter((r["action"], r["edges"]) for r in rows)

    def nominate(self, source, actor, g, category):
        if self.stage and actor in self.s.joint.plans:
            from src.coding.swarm_search import fingerprint as sha

            self.picks[sha(self.s.materialize(source))] = (
                "".join(map(str, self.s.joint.plans[actor])),
                g.action,
                g.edges,
                fingerprint(category),
            )

    def seal(self, selected):
        if not self.stage:
            return
        picks = self.picks
        if selected in picks:
            self.proposals[self.stage] = (
                self.s.path,
                selected,
                self.s.epoch[2],
                *picks[selected],
            )
            self.s.record("hierarchy-nominee", check=self.stage)

    def commit(self, status):
        g = self.graph
        ws = g.ws
        if (
            self.mode != "shared"
            or status != "done"
            or not self.proposals
            or ws.verified_revision != ws.revision
            or not g.checks.keys() <= ws.passed
            or self.s.o.control.pause
            or self.s.o.control.is_cancelled("main")
            or self.s.unresolved()
        ):
            return
        good = self.valid()
        current = {
            k
            for name, (rev, k) in g.observed.items()
            if rev == ws.revision and k in good and name in g.plan
        }
        if len(current) != len(g.plan):
            return
        assembly = integration(good, current)
        if not assembly or assembly not in current:
            return
        self.s.record("hierarchy-assembly", members=len(current))
        if not self.store:
            return
        gate = next(
            (
                key
                for rev, key in g.observed.values()
                if rev == ws.revision
                and self.covers(good, key)
                and closure(good, key)
                and current <= self.covered_steps(good, key)
            ),
            None,
        )
        if not gate:
            self.s.record("hierarchy-quarantine", reason="missing-independent-gate")
            return
        rows = [
            dict(row, id=fingerprint([key, gate]), assembly=gate)
            for key, row in self.receipts(good).items()
            if key in current
        ]
        if not rows:
            return
        from src.coding.harness import _atomic

        try:
            with memory_update(self.store):
                data = merge(self.read(self.store), rows)
                _atomic(self.store, json.dumps(data, separators=(",", ":")))
            self.s.record("hierarchy-save", entries=len(data))
        except (OSError, ValueError, RecursionError):
            self.s.record("hierarchy-store-unavailable")
