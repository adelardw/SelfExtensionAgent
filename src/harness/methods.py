"""Small, closed portfolio. A proposal is never a write, a preview is never delivery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

from src.coding.context import memory_items, memory_update
from src.coding.control import Steered
from src.coding.coordination import files
from src.coding.swarm_evidence import lean_body
from src.security.integrity import protect_agent_write, require_integrity
from src.security.sensitive import SecurityViolation

from .action_policy import Option, Room, rank
from .repair_policy import export, scope, update, validate

TACTICS = {
    "normalize": "simp_all",
    "linear": "omega",
    "combine": "simp_all <;> omega",
    "saturate": "grind",
    "split": "constructor <;> simp_all <;> grind",
}


def induction(statement):
    """Offer one bounded induction on an explicit binder, never user-supplied tactics."""
    if len(statement) > 1600:
        return None
    match = re.search(
        r"\(([a-zA-Z]\w{0,31})\s*:\s*(List [a-zA-Z]\w*|Nat)\)", statement, re.ASCII
    )
    if not match:
        # Grouped implicit binders and inductive relations. Only identifiers
        # enter tactics, never a user-provided expression or a proof fragment.
        relation = re.search(
            r"\(([a-zA-Z]\w{0,30})\s*:\s*\w+\s+(?:~|≺|⊆)\s+\w+\)", statement
        )
        group = re.search(
            r"[({]([a-zA-Z][\w₀-₉]*(?: +[a-zA-Z][\w₀-₉]*){0,7})\s*:\s*List +\w+[)}]",
            statement,
        )
        if not (relation or group):
            return None
        name = relation[1] if relation else group[1].split()[0]
        if len(name) > 32 or name in {
            "by",
            "end",
            "do",
            "where",
            "in",
            "theorem",
            "sorry",
            "admit",
        }:
            return None
        return "induction " + name + " <;> simp_all"
    name, typ = match.groups()
    if name in {"by", "end", "do", "where", "in", "theorem", "sorry", "admit"}:
        return None
    if typ == "Nat" and not re.search(r"(?:\^|\*|succ|rec|sum|fold)", statement):
        return None
    return "induction " + name + " <;> simp_all <;> grind"


def goal_shape(statement):
    if re.search(r"\b(List|Array|Option|Finset)\b", statement):
        return "structural"
    if re.search(r"[≤≥<>+%]|\b(?:Nat|Int)\b", statement):
        return "arithmetic"
    return "logical"


def destination(task):
    """Only unambiguous creation requests with one supplied statement and no existing code."""
    if (
        len(task.encode()) > 6000
        or len(re.findall(r"(?m)^\s*theorem\s+\w+", task)) != 1
        or task.count(":= by") != 1
    ):
        return None
    targets = [p for p in files(task) if p.endswith(".txt")]
    if not targets and "\nimport Std\n" in task:
        targets = [p for p in files(task) if p.endswith(".lean")]
    if len(targets) != 1:
        return None
    path = targets[0]
    if (
        (not path.endswith(".lean") and not lean_body(task, path, None))
        or any(t.startswith(".") or t == "tests" for t in Path(path).parts)
        or Path(path).is_absolute()
        or Path(path).name.startswith(("test_", "conftest."))
        or not re.search(
            r"(?:^|[.!?]\s+)(?:create|write)\s+`?"
            + re.escape(path)
            + r"`?(?=[.,:]?\s|$)",
            task,
            re.IGNORECASE | re.MULTILINE,
        )
        or re.search(
            r"\b(?:avoid|forbid\w*|without|must use|do not use|banned|only use)\b",
            task,
            re.IGNORECASE,
        )
    ):
        return None
    return path


def header(task, path, check):
    """For whole files require an explicit operator-pinned theorem and import.
    Never copy commands, additional declarations, syntax extensions or strings.
    """
    if not path.endswith(".lean"):
        return ""
    match = re.search(
        r"(?m)^import Std\n(theorem ([A-Za-z]\w*) [^\n]{1,1200} := by)\s*\Z", task
    )
    if not match or check != "lean:" + path + "#" + match[2]:
        return None
    if not re.fullmatch(r"[\w (){}:.,=+*%←→<>≤≥∀∃∧∨↔≠∈∉/-]+", match[1]) or any(
        t in match[1] for t in ("--", "/-", "-/", ";")
    ):
        return None
    return match[0].rstrip() + "\n"


class Portfolio:
    """Track only whether a fixed tactic survives the registered check, never proof truth."""

    def __init__(self, search, task, check):
        self.search = search
        owner = search.o
        self.check = check
        self.shape = goal_shape(task.rsplit("theorem ", 1)[-1])
        self.tactics = TACTICS
        if getattr(search, "stress", False):
            extra = induction(task.rsplit("theorem ", 1)[-1])
            if extra:
                self.tactics = {**TACTICS, "induction": extra}
        self.tried = set()
        self.pending = None
        self.stats = {}
        graph = getattr(owner.harness, "swarm_graph", None)
        self.store = (
            graph.path.with_name("swarm-methods.json")
            if graph and owner.harness.config.get("swarm_memory") != "off"
            else None
        )
        identity = hashlib.sha256(
            json.dumps(
                [check, owner.ws.checks[check], self.tactics], sort_keys=True
            ).encode()
        ).hexdigest()
        self.key = scope(
            owner.harness.config, "proof-portfolio-v1:" + identity, False, self.shape
        )
        if self.store:
            try:
                self.stats = self.load().get(self.key, {})
            except (OSError, ValueError, RecursionError):
                self.disable()

    def disable(self):
        self.store = None
        self.search.record("method-memory", status="unavailable")

    def load(self):
        if self.store.resolve() != self.store:
            raise ValueError("redirected memory")
        return validate(
            memory_items(self.store, strict=True), actions=(*TACTICS, "induction")
        )

    def choose(self):
        options = {"model": Option(0.39)}
        for name in self.tactics:
            if name in self.tried:
                continue
            prior = {
                "induction": 0.88,
                "linear": 0.93 if self.shape == "arithmetic" else 0.18,
                "saturate": 0.81,
                "normalize": 0.94 if self.shape == "structural" else 0.7,
                "combine": 0.75 if self.shape == "arithmetic" else 0.5,
                "split": 0.66 if self.shape == "logical" else 0.41,
            }[name]
            n, passed, millis = self.stats.get(name, (0, 0, 0))
            value = (2 * prior + passed) / (n + 2) - min(
                0.2, millis / ((n + 2) * 30000)
            )
            options[name] = Option(value, seconds=6)
        return rank(self.search.record, "method", Room.read(self.search.o), options)

    def observe(self, action, accepted, elapsed):
        from src.coding.harness import _atomic

        if not self.store:
            return
        try:
            with memory_update(self.store):
                table = self.load()
                update(table, self.key, action, accepted, elapsed)
                _atomic(self.store, json.dumps(export(table)))
                self.stats = table[self.key]
        except (OSError, ValueError, RecursionError):
            self.disable()

    def confirm(self, name, result):
        if not self.pending or name != self.check:
            return
        action, path, digest, elapsed = self.pending
        self.pending = None
        owner = self.search.o
        ws = owner.ws
        try:
            if (
                owner.control.version()
                or owner.control.pause
                or owner.control.expired()
                or result.get("denied")
                or result.get("timed_out")
                or result.get("exit_code") == -1
                or ws.last_check_revision != ws.revision
                or ws.changed != {path}
                or ws.file_digest(path) != digest
                or name not in ws.passed
                or result.get("ok") is not True
            ):
                return
            self.observe(action, True, elapsed)
            self.search.record("method-confirmed", method=action, check=name)
        except (OSError, ValueError):
            self.disable()


async def formal_turn(search, task, checks, schema, frontier):
    """Try constant tactics in the existing isolated preview. No generated shell commands."""
    owner = search.o
    ws = owner.ws
    path = destination(task)
    if (
        not path
        or len(checks) != 1
        or owner.control.version()
        or ws.browser_runtime
        or ws.changed
    ):
        return
    name = next(iter(checks))
    prefix = header(task, path, name)
    if prefix is None or name not in ws.checks or path in ws.checks[name][1:]:
        return
    search.epoch = (
        owner.control.version(),
        owner.scheduler.nodes["main"].generation,
        ws.revision,
    )
    if not search.current():
        return
    baseline = None
    try:
        require_integrity()
        target = ws.path(path)
        protect_agent_write(target)
        if target != ws.root / path or target.exists() or target.is_symlink():
            return
        baseline = search.snapshot()
        portfolio = search.portfolio = Portfolio(search, task, name)
        async with asyncio.timeout(min(18, Room.read(owner).seconds)):
            for _ in range(3):
                method = portfolio.choose()
                if method == "model":
                    return
                body = prefix + "  " + portfolio.tactics[method] + "\n"
                turn = schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": path, "content": body},
                    }
                )
                if not frontier.allowed(turn):
                    return
                if not search.current():
                    raise Steered()
                portfolio.tried.add(method)
                started = time.monotonic()
                result = await owner.control.call(
                    lambda body=body: ws.preview_candidate(name, path, body)
                )
                ms = int((time.monotonic() - started) * 1000)
                if (
                    not search.current()
                    or search.snapshot() != baseline
                    or target.exists()
                    or target.is_symlink()
                ):
                    raise Steered()
                if (
                    result.get("denied")
                    or result.get("timed_out")
                    or result.get("exit_code") == -1
                ):
                    return
                ok = result.get("ok") is True
                search.record("method-preview", method=method, ok=ok, ms=ms)
                if ok:
                    portfolio.pending = (
                        method,
                        path,
                        hashlib.sha256(body.encode()).hexdigest(),
                        ms,
                    )
                    return turn
                if result.get("ok") is False and result.get("exit_code") == 1:
                    portfolio.observe(method, False, ms)
    except SecurityViolation:
        raise
    except (TimeoutError, ValueError, OSError) as exc:
        search.record("method-abstain", reason=type(exc).__name__)
        if baseline is not None and (
            not search.current() or baseline != search.snapshot()
        ):
            raise Steered() from None
