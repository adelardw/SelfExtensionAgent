"""Finite policies on a frozen model. Feedback changes preference, never access."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from src.coding.context import memory_items, memory_update
from .repair_policy import diagnostic, export, scope, update, validate
from .verification import eligible


@dataclass(frozen=True)
class Choice:
    harness: str
    key: str
    signal: str
    utility: float
    samples: int


class Adaptation:
    """Rank approved alternatives. Keep negative outcomes separate from inconclusive ones."""

    def __init__(self, search):
        self.search = search
        self.reg = search.o.scheduler.harnesses
        self.pool = self.reg.candidates
        self.path = None
        self.stats = {}
        self.pending = None
        self.actors = {}
        self.scores = []
        self.taken = set()
        cfg = search.o.harness.config
        graph = getattr(search.o.harness, "swarm_graph", None)
        if graph and cfg.get("swarm_memory") != "off" and not graph.damaged:
            self.path = graph.path.with_name("swarm-choices.json")
            try:
                self.stats = self.read()
            except (ValueError, OSError, RecursionError):
                self.path = None
                search.record("choice-memory", status="unavailable")

    def read(self):
        if self.path.resolve() != self.path:
            raise ValueError("Invalid choice memory")
        return validate(memory_items(self.path, strict=True), actions=self.pool)

    def choose(self, parent, branch, data):
        s = self.search
        p = s.o.scheduler.nodes[parent]
        # Never override an explicit appointment or replace the selection/verifier protocol.
        if (
            branch.harness != "inherit"
            or branch.mode in self.reg.defaults
            or p.binding.group != "native"
            or branch.mode not in ("implement", "reason", "repair", "review")
            or "stage_task" in data
            or "target_function" in data
            or "candidates" in data
        ):
            return branch, None
        signal = (
            diagnostic(
                str(data.get("failure", "")), s.proof_block or bool(s.proof_prefix)
            )
            if data.get("failure")
            else "fresh"
        )
        checks = [(name, s.o.ws.checks[name]) for name in s.checks]
        identity = hashlib.sha256(
            json.dumps([self.reg.digest, checks], sort_keys=True).encode()
        ).hexdigest()
        key = scope(
            s.o.harness.config,
            identity + "|" + s.family,
            bool(s.expected),
            branch.mode + "|" + signal,
        )
        budget = s.o.policy.budget
        remaining = budget.packet()["remaining"] - s.o.parent_reserve
        tight = remaining < 9000 or budget.auxiliary_left <= 1
        ranked = []
        for name in self.pool:
            recipe = self.reg.recipes[name]
            if name not in p.binding.children:
                continue
            if recipe.context == "isolated" and (
                data.get("failure") or data.get("draft") or s.expected
            ):
                continue
            if name != "native" and branch.mode not in recipe.modes:
                continue
            # A generated brief must fit in the budget. A local failure costs
            # less to repair than a second full derivation.
            prior = 0.56
            if name != "native":
                local = signal in ("syntax", "api", "shape", "boundary", "types")
                prior += 0.08 if local and recipe.effort == "low" else 0
                prior += (
                    0.08
                    if signal in ("counterexample", "logic", "proof")
                    and recipe.effort == "medium"
                    else 0
                )
                prior += (
                    0.08 if signal == "fresh" and recipe.context == "isolated" else 0
                )
                prior -= 0.03 if recipe.effort == "high" else 0
                if tight:
                    prior += 0.08 if recipe.effort == "low" else -0.15
            n, w, cost = self.stats.get(key, {}).get(name, (0, 0, 0))
            utility = (3 * prior + w) / (3 + n) - min(0.22, cost / ((n + 3) * 30000))
            if (key, name) in self.taken:
                utility -= 0.15
            ranked.append(Choice(name, key, signal, round(utility, 5), n))
        if not ranked:
            return branch, None
        best = max(ranked, key=lambda c: c.utility)
        self.taken.add((key, best.harness))
        s.record(
            "harness-choice",
            mode=branch.mode,
            parent=parent,
            selected=best.harness,
            signal=signal,
            pressure=tight,
            options={x.harness: [x.utility, x.samples] for x in ranked},
        )
        return branch.model_copy(update={"harness": best.harness}), best

    def outcome(self, actor, source, passed):
        if actor not in self.actors:
            return
        choice = self.actors.pop(actor)
        node = self.search.o.scheduler.nodes[actor]
        self.scores.append((choice, source, passed, node.tokens))
        if not passed:
            update(self.stats, choice.key, choice.harness, False, node.tokens)

    def seal(self, selected):
        s = self.search
        if self.scores:
            self.pending = (
                s.path,
                hashlib.sha256(s.materialize(selected).encode()).hexdigest(),
                selected,
                s.epoch,
                set(s.checks),
            )

    def confirm(self, name, result):
        if not self.pending:
            return
        path, digest, source, epoch, checks = self.pending
        if name not in checks:
            return
        s = self.search
        o = s.o
        ws = o.ws
        if (
            result.get("denied")
            or result.get("swarm_disputed")
            or result.get("timed_out")
            or result.get("exit_code") == -1
            or o.control.pause
            or o.control.expired()
            or o.control.is_cancelled("main")
            or epoch[:2] != (o.control.version(), o.scheduler.nodes["main"].generation)
            or ws.revision != epoch[2] + 1
            or getattr(ws, "last_check_revision", None) != ws.revision
        ):
            self.pending = None
            return
        if result.get("ok") and (
            not checks <= ws.passed or ws.verified_revision != ws.revision
        ):
            return
        self.pending = None
        try:
            if ws.file_digest(path) != digest:
                return
            observations = []
            for choice, draft, passed, tokens in self.scores:
                if passed and draft != source:
                    continue
                won = bool(passed and result.get("ok"))
                if won and (
                    s.verification is None
                    or s.disputed(path, digest)
                    or not eligible(s, path, digest)
                ):
                    s.record("harness-abstain", harness=choice.harness)
                    continue
                observations.append((choice.key, choice.harness, won, tokens))
                s.record(
                    "harness-feedback", harness=choice.harness, won=won, tokens=tokens
                )
            if observations and self.path:
                from src.coding.harness import _atomic

                with memory_update(self.path):
                    table = self.read()
                    for row in observations:
                        update(table, *row)
                    _atomic(self.path, json.dumps(export(table)))
        except (ValueError, OSError, RecursionError):
            s.record("choice-memory", status="write-failed")


def construction_hint(task):
    """Use only the current request. Never key on project, model or task id."""
    import re
    from .verification import HEADER

    declarations = HEADER.findall(task)
    if not declarations:
        return ""
    hints = [
        "Before writing, privately trace the smallest valid case and a counterexample to the obvious shortcut. Use the exact interface. Return compact source without a demo."
    ]
    if re.search(
        r"\b(?:stable|overflow|large|small|probability|logarithm|precision|numerical)\b",
        task,
        re.I,
    ):
        hints.append(
            "Check ties, constant data and large common offsets. Avoid subtracting nearly equal large quantities and unsafe intermediate exponentials."
        )
    if re.search(r"\b(?:linear|amortized|complexity|O\()\b", task, re.I):
        hints.append(
            "Choose a maintained invariant before coding. Count work across all iterations. Check strict vs inclusive boundaries, repeated values and signed inputs if allowed."
        )
    if len(declarations) > 1:
        hints.append(
            "Trace the output of each helper through its consumer. Preserve ordering, shape and ownership."
        )
    return "\n" + " ".join(hints)
