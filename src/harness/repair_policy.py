"""Small, model-scoped repair policy. Positive rewards require evidence."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass

from src.coding.context import memory_items, memory_update

ACTIONS = ("local", "components", "repair", "independent", "pair", "reference")
LIMIT = 128


def diagnostic(error, proof=False):
    for category, pattern in (
        ("syntax", r"SyntaxError|IndentationError|unexpected token|unterminated"),
        (
            "api",
            r"ImportError|NameError|AttributeError|ModuleNotFound|unexpected keyword|unknown (?:identifier|constant)",
        ),
        ("shape", r"broadcast|dimension|shape mismatch|axiserror|not aligned"),
        (
            "boundary",
            r"IndexError|ZeroDivisionError|KeyError|StopIteration|empty sequence",
        ),
        ("types", r"TypeError|type mismatch|ValueError|failed to synthesize"),
        ("counterexample", r"counterexample|AssertionError|assertion failed"),
    ):
        if re.search(pattern, error, re.IGNORECASE):
            return category
    return "proof" if proof else "logic"


def scope(config, family, edit, category):
    fields = [
        "repair-v1",
        config.get("backend"),
        config.get("model"),
        family,
        bool(edit),
        category,
    ]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def validate(rows, actions=ACTIONS):
    if not isinstance(rows, list) or len(rows) > LIMIT:
        raise ValueError("invalid policy size")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "stats"}:
            raise ValueError("invalid policy row")
        key, stats = row["id"], row["stats"]
        if (
            not isinstance(key, str)
            or not re.fullmatch("[a-f0-9]{64}", key)
            or key in result
            or not isinstance(stats, dict)
        ):
            raise ValueError("invalid context")
        for action, counts in stats.items():
            if (
                action not in actions
                or not isinstance(counts, list)
                or len(counts) != 3
                or any(type(x) is not int or x < 0 for x in counts)
                or not counts[1] <= counts[0] <= 32
                or counts[2] > 10**9
            ):
                raise ValueError("invalid counts")
        result[key] = stats
    return result


def update(table, key, action, won, tokens):
    stats = table.pop(key, {}).copy()
    n, wins, cost = stats.get(action, [0, 0, 0])
    if n >= 32:
        n, wins, cost = n // 2, wins // 2, cost // 2
    stats[action] = [n + 1, wins + int(won), cost + min(10**7, max(0, int(tokens)))]
    table[key] = stats
    if len(table) > LIMIT:
        del table[next(iter(table))]


def export(table):
    return [{"id": key, "stats": stats} for key, stats in table.items()]


def local_proposal(source, error, path):
    fenced = re.fullmatch(
        r"\s*```(?:python|py|lean4?)?\s*\n(.*?)\n```\s*", source, re.DOTALL
    )
    if fenced:
        return fenced[1] + "\n"
    if not path.endswith(".py"):
        return None
    match = re.search(r"NameError: name '([a-zA-Z_]\w*)' is not defined", error)
    if not match:
        return None
    import ast

    name = match[1]
    libraries = {
        "collections": ("Counter", "defaultdict", "deque"),
        "functools": ("lru_cache", "reduce", "cache"),
        "itertools": ("chain", "groupby", "islice", "pairwise"),
        "typing": ("Iterable", "Iterator", "Optional", "List", "Dict"),
    }
    module = next((k for k, names in libraries.items() if name in names), None)
    if module:
        statement = f"from {module} import {name}"
    elif (
        name
        in {
            "re",
            "math",
            "itertools",
            "functools",
            "collections",
            "statistics",
            "bisect",
            "heapq",
            "json",
        }
        and name in sys.stdlib_module_names
    ):
        statement = f"import {name}"
    else:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError):
        return None
    if not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(tree)):
        return None
    line = 0
    for i, node in enumerate(tree.body):
        if (i == 0 and ast.get_docstring(tree) is not None) or (
            isinstance(node, ast.ImportFrom) and node.module == "__future__"
        ):
            line = node.end_lineno
        else:
            break
    lines = source.splitlines(keepends=True)
    lines.insert(line, statement + "\n")
    return "".join(lines)


@dataclass
class Attempt:
    key: str
    action: str
    tokens: int
    winners: set[str]


class RepairPolicy:
    def __init__(self, search):
        self.search = search
        cfg = search.o.harness.config
        self.mode = cfg.get("swarm_routing", "adaptive")
        # A caller may inject a model independently of the harness defaults.
        actual = getattr(getattr(search.o, "model", None), "config", None) or {}
        self.config = {k: actual.get(k) or cfg.get(k) for k in ("backend", "model")}
        self.proof = search.proof_block or bool(search.proof_prefix)
        self.error = "\n".join(f[2] for f in search.failed)
        self.category = diagnostic(self.error, self.proof)
        self.recent = {}
        self.adaptive = self.mode == "adaptive" and getattr(search, "stress", False)
        self.recovery = None
        if (
            self.mode == "adaptive"
            and cfg.get("swarm_recovery") is True
            and cfg.get("swarm_actions", True) is True
        ):
            from .recovery_cost import Recovery

            self.recovery = Recovery(self)
            self.category = self.recovery.category("main", self.category)
        self.attempts = []
        self.pending = None
        self.reference = ""
        self.table = {}
        graph = getattr(search.o.harness, "swarm_graph", None)
        self.path = None
        if (
            graph
            and self.mode == "adaptive"
            and cfg.get("swarm_memory") != "off"
            and self.config["model"]
        ):
            # Never mix public-only rewards with calibrated routing history.
            verified = getattr(search, "verification", None) is not None
            self.path = graph.path.with_name(
                "swarm-routing-verified.json" if verified else "swarm-routing.json"
            )
        try:
            self.table = validate(cfg.get("swarm_priors", []))
            if self.path:
                self.table.update(self.load())
        except (OSError, ValueError, RecursionError):
            self.path = None
            search.record("repair-memory", status="unavailable")

    def load(self):
        if self.path.resolve() != self.path:
            raise ValueError("unsafe routing path")
        return validate(memory_items(self.path, strict=True))

    def key(self, category):
        return scope(self.config, self.search.family, self.search.expected, category)

    def utilities(self, category, defaults):
        key = self.key(category)
        scores, support, general_support = {}, {}, {}
        for action, prior in defaults.items():
            n, wins, cost = self.table.get(key, {}).get(action, (0, 0, 0))
            # Back off to the same model's public history across domains. At
            # most two equivalent observations, even on a large dev corpus.
            general = scope(self.config, "*", False, "*")
            m, good, _ = self.table.get(general, {}).get(action, (0, 0, 0))
            mass = min(2, m / 2) if not self.search.expected else 0
            prior = (3 * prior + mass * (1 + good) / (2 + m)) / (3 + mass)
            # Three pseudo-observations. Token price is bounded to prevent starvation.
            repeats = sum(a.key == key and a.action == action for a in self.attempts)
            scores[action] = round(
                (3 * prior + wins) / (3 + n)
                - min(0.18, cost / (3 + n) / 60000)
                - 0.24 * repeats,
                5,
            )
            support[action] = n
            general_support[action] = m if mass else 0
        return scores, support, general_support

    def decide(self, category, defaults):
        scores, support, general_support = self.utilities(category, defaults)
        choice = max(scores, key=scores.get)
        if (
            "pair" in scores
            and self.mode == "adaptive"
            and self.search.o.harness.config.get("swarm_actions", True)
        ):
            from .action_policy import Option, Room, rank

            options = {}
            for action, score in scores.items():
                width = 2 if action == "pair" else 1
                options[action] = Option(score, 3000 * width, width, 15)
            # If time is too short to start another job, yield to integration.
            options["return"] = Option(0)
            choice = rank(
                self.search.record, "repair", Room.read(self.search.o), options
            )
        self.search.record(
            "repair-choice",
            category=category,
            action=choice,
            scores=scores,
            support=support,
            general_support=general_support,
            cold=max(defaults, key=defaults.get),
        )
        return choice

    def observe(self, action, start, winners, category=None):
        key = self.key(category or self.category)
        self.attempts.append(
            Attempt(
                key,
                action,
                max(0, self.search.o.policy.budget.spent - start),
                set(winners),
            )
        )

    async def local(self, source):
        if self.recovery:
            return await self.recovery.local(source)
        s = self.search
        if s.expected:
            return None
        proposal = local_proposal(source, self.error, s.path)
        if (
            proposal
            and not s.digest_seen(proposal)
            and self.decide(self.category, {"local": 0.84, "skip": 0.26}) == "local"
        ):
            start = s.o.policy.budget.spent
            await s.evaluate("local-repair", proposal)
            if proposal in s.contract_checks:
                self.observe("local", start, s.passing)
            if s.passing:
                return s.passing[0]
        return None

    def components(self):
        if self.recovery:
            return self.recovery.components()
        return (
            self.decide(self.category, {"components": 0.65, "whole": 0.44})
            == "components"
        )

    def choose(self, parent, anchor, jobs):
        category = diagnostic(anchor.error, self.proof)
        if self.recovery:
            return self.recovery.wave(
                anchor,
                jobs,
                self.recovery.category(anchor.actor, category),
                parent=parent,
            )
        self.wave_category = category
        self.wave_start = self.search.o.policy.budget.spent
        targeted = next((j for j in jobs if j.role == "repair"), None)
        fresh = next((j for j in jobs if j.role in ("reason", "implement")), None)
        if not targeted or not fresh or len(jobs) > 2:
            self.wave_action = None
            return jobs
        # A precise exception is usually cheaper to patch than to rederive.
        defaults = {"pair": 0.60, "repair": 0.48, "independent": 0.40}
        if category in ("syntax", "api", "types", "boundary", "shape"):
            defaults["repair"] = 0.74
        if category == "proof":
            defaults["independent"] = 0.63
        if self.adaptive:
            from src.coding.swarm_utility import signature

            # Learn only from actual failed validations during this search.
            # A change in the failing check can be progress even when both fail.
            self.wave_error = signature(anchor.error)
            self.wave_checks = anchor.checks
            self.wave_roles = tuple(
                "repair" if j is targeted else "independent" for j in jobs
            )
            blocked = self.recent.get(self.wave_error, set())
            if blocked:
                if "repair" in blocked:
                    defaults["independent"] += 0.39
                elif "independent" in blocked:
                    defaults["repair"] += 0.34
                if {"repair", "independent"} <= blocked:
                    defaults["pair"] += 0.38
                self.search.record(
                    "repair-stall", category=category, blocked=sorted(blocked)
                )
            elif category == "counterexample":
                defaults["repair"] += 0.18
        self.wave_action = self.decide(category, defaults)
        return {
            "return": [],
            "pair": jobs,
            "repair": [targeted],
            "independent": [fresh],
        }[self.wave_action]

    def wave_result(self, results):
        if self.recovery:
            self.recovery.finish(results)
            return
        if self.adaptive and self.wave_action and results:
            from src.coding.swarm_utility import signature

            roles = (
                self.wave_roles if self.wave_action == "pair" else (self.wave_action,)
            )
            for role, result in zip(roles, results, strict=True):
                if (
                    result
                    and not result.passed
                    and result.checks <= self.wave_checks
                    and signature(result.error) == self.wave_error
                ):
                    self.recent.setdefault(self.wave_error, set()).add(role)
        if self.wave_action and results and all(results):
            self.observe(
                self.wave_action,
                self.wave_start,
                [r.source for r in results if r.passed],
                self.wave_category,
            )

    def seal(self, source):
        s = self.search
        digest = hashlib.sha256(s.materialize(source).encode()).hexdigest()
        if self.reference and getattr(self, "delivered", False):
            self.observe(
                "reference",
                self.reference_start,
                [source] if source in s.passing else [],
            )
        if self.attempts:
            self.pending = (digest, source, s.epoch, s.path, set(s.checks))

    def confirm(self, name, ok):
        if not self.pending:
            return
        digest, source, epoch, path, required = self.pending
        if name not in required:
            return
        o = self.search.o
        ws = o.ws
        if (
            epoch[:2] != (o.control.version(), o.scheduler.nodes["main"].generation)
            or ws.revision != epoch[2] + 1
            or o.control.is_cancelled("main")
            or o.control.expired()
            or o.control.pause
        ):
            self.pending = None
            return
        try:
            if ws.file_digest(path) != digest:
                self.pending = None
                return
        except (OSError, ValueError):
            self.pending = None
            return
        if ok and (
            ws.verified_revision != ws.revision or not required.issubset(ws.passed)
        ):
            return
        self.pending = None
        from .verification import eligible

        trusted = eligible(self.search, path, digest)
        if ok and trusted and self.recovery and self.recovery.evolution:
            self.recovery.evolution.confirm(source)
        observations = []
        for attempt in self.attempts:
            if attempt.winners and source not in attempt.winners:
                continue
            won = bool(ok and source in attempt.winners)
            if not won or trusted:
                observations.append((attempt.key, attempt.action, won, attempt.tokens))
            self.search.record(
                "repair-feedback",
                scope=attempt.key,
                action=attempt.action,
                won=won,
                eligible=not won or trusted,
                tokens=attempt.tokens,
            )
        if not self.path or not observations:
            return
        from src.coding.harness import _atomic

        try:
            with memory_update(self.path):
                table = self.load()
                for key, action, won, tokens in observations:
                    if key not in table and key in self.table:
                        table[key] = self.table[key]
                    update(table, key, action, won, tokens)
                    if not self.search.expected:
                        general = scope(self.config, "*", False, "*")
                        if general not in table and general in self.table:
                            table[general] = self.table[general]
                        update(
                            table,
                            general,
                            action,
                            won,
                            tokens,
                        )
                _atomic(self.path, json.dumps(export(table)))
        except (OSError, ValueError, RecursionError):
            self.search.record("repair-memory", status="write-failed")
