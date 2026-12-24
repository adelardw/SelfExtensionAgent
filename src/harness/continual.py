"""Model-specific online control of the proposal interface, without weight updates.

A successful observation means "host could consume this proposal", never "solved".
No instructions, task identifiers, source, check output or hidden grades are stored.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from src.coding.budget import BudgetExceeded
from src.coding.context import memory_items, memory_update
from src.coding.model import OpenRouterModel, OutputBudgetExceeded, draft_text_transport
from src.security.sensitive import SecurityViolation

FORMATS = ("body", "lines", "patch")
WIRE = ("default-api", "text-api")
OUTCOMES = ("valid", "schema", "invalid", "truncated")
LIMIT = 128
HINTS = {
    "schema": "Previous output violated the response schema. Use the exact field and type requested.",
    "invalid": "Previous edit was not applicable. Check indentation, boundaries and that the replacement differs.",
    "truncated": "Previous generation exceeded the output limit. Keep the edit compact.",
}
SHAPE = {
    "body": 'Return {"content":"..."} with escaped newlines and no other fields.',
    "lines": 'Return {"lines":["..."]} with one physical line per string, preserving spaces.',
    "patch": 'Return {"edits":[{"start":1,"end":1,"lines":["..."]}]}. Use actual line numbers.',
}


class Profile:
    """Sliding Beta means with a small deterministic uncertainty bonus."""

    def __init__(self, model, protocol, rows=(), *, conservative=False):
        self.conservative = conservative
        self.key = hashlib.sha256(json.dumps([model, protocol]).encode()).hexdigest()
        self.rows = []
        self.pending = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "id",
                "kind",
                "choice",
                "status",
            }:
                raise ValueError("invalid format memory")
            if row["id"] != self.key:
                raise ValueError("foreign profile")
            self._validate(row["kind"], row["choice"], row["status"])
            self.rows.append(dict(row))
        self.rows = self.rows[-LIMIT:]

    @staticmethod
    def _validate(kind, choice, status):
        if (
            kind not in ("py", "lean", "worker-py", "worker-lean", "module-py")
            or choice not in FORMATS + WIRE
            or status not in OUTCOMES
        ):
            raise ValueError("invalid format observation")

    def observe(self, kind, choice, status):
        self._validate(kind, choice, status)
        row = {"id": self.key, "kind": kind, "choice": choice, "status": status}
        self.rows = (self.rows + [row])[-LIMIT:]
        self.pending = (self.pending + [row])[-LIMIT:]

    def prefer_text(self, kind):
        """Conservative switch. A good schema history never forces exploration."""
        recent = [r for r in self.rows if r["kind"] == kind and r["choice"] in WIRE][
            -32:
        ]
        counts = {
            wire: Counter(r["status"] for r in recent if r["choice"] == wire)
            for wire in WIRE
        }
        constrained, soft = (counts[k] for k in WIRE)
        bad = constrained["schema"] + constrained["invalid"]
        if bad < 2 or bad * 4 < constrained.total():
            return False
        return (1 + soft["valid"]) / (2 + soft.total()) + 0.1 >= (
            1 + constrained["valid"]
        ) / (2 + constrained.total()) or not soft

    def choose(self, kind, default="body", allowed=("body", "lines")):
        if not allowed or any(c not in FORMATS for c in allowed):
            raise ValueError("no admissible representation")
        rows = [r for r in self.rows if r["kind"] == kind and r["choice"] in FORMATS]
        # Do not pay for forced exploration when the host already consumes
        # the default reliably. A rejected representation is excluded on retry.
        if self.conservative and default in allowed:
            history = [r for r in rows if r["choice"] == default][-32:]
            if len(history) >= 10 and sum(
                r["status"] == "valid" for r in history
            ) * 10 >= 9 * len(history):
                return default
        # Sample an untried interface only after ten comparable observations.
        # This also permits recovery from a stale preference as the window rolls.
        if len(rows) >= 10:
            unseen = [c for c in allowed if not any(r["choice"] == c for r in rows)]
            if unseen:
                return unseen[0]

        def score(choice):
            seen = Counter(r["status"] for r in rows if r["choice"] == choice)
            n = sum(seen.values())
            # As an arm acquires evidence, prefer observed reliability.
            value = (1 + seen["valid"]) / (2 + n)
            return value + 0.18 / (1 + n) ** 0.5 - 0.15 * seen["truncated"] / (
                n + 1
            ), choice == default

        return max(allowed, key=score)


class Controller:
    """One run. Project storage follows the existing workspace memory boundary."""

    def __init__(self, search):
        self.search = search
        host = search.o.harness
        cfg = host.config
        mode = cfg["swarm_continual"]
        if mode not in ("session", "project"):
            raise ValueError("swarm_continual must be session or project")
        model = getattr(host.model, "name", None) or cfg.get("model")
        protocol = [
            cfg.get(k)
            for k in (
                "backend",
                "structured_output",
                "action_protocol",
                "provider_only",
                "max_output_tokens",
            )
        ]
        self.transport = (
            isinstance(host.model, OpenRouterModel)
            and cfg.get("structured_output", "auto") == "auto"
            and host.model.config.get("structured_output", "auto") == "auto"
            and cfg.get("swarm_adapt_transport", True) is True
        )
        self.allow_patch = cfg.get("swarm_line_patches") is True
        # Collective search can probe the compact interface on rejection.
        # An explicit operator opt-out still takes precedence.
        self.patch_recovery = (
            cfg.get("swarm_collective") in ("adaptive", "audit", "send", "hold")
            and cfg.get("swarm_line_patches", True) is True
        )
        self.path = None
        self.last = None
        self.retry_used = False
        self.profile = Profile(model, protocol, conservative=True)
        graph = getattr(host, "swarm_graph", None)
        # Artifact receipts remain session-only under the unified runtime.
        # A separate, explicit project opt-in may retain format counters only.
        if mode == "project" and model and graph and not graph.damaged:
            directory = None
            if graph.mode == "project":
                directory = graph.path.parent
            elif (
                graph.mode == "session"
                and cfg.get("swarm_unified") is True
                and cfg.get("swarm_memory") == "project"
                and cfg.get("learn", True) is True
            ):
                directory = graph.ws.directory.parent
            if directory is not None:
                self._load(directory / ("format-" + self.profile.key + ".json"), model, protocol)
        search.record(
            "profile-start", samples=len(self.profile.rows), persistent=bool(self.path)
        )

    def _load(self, p, model, protocol):
        try:
            if p.resolve() != p or p.is_symlink():
                raise ValueError("unsafe memory path")
            self.profile = Profile(
                model, protocol, memory_items(p, strict=True), conservative=True
            )
            self.path = p
        except (OSError, ValueError, RecursionError):
            self.search.record("profile-unavailable")

    def commit(self):
        if not self.path or not self.profile.pending:
            return
        try:
            with memory_update(self.path):
                rows = memory_items(self.path, strict=True)
                # Revalidate under the lock before merging concurrent sessions.
                if any(r.get("id") != self.profile.key for r in rows):
                    raise ValueError("profile drift")
                for row in rows:
                    if set(row) != {"id", "kind", "choice", "status"}:
                        raise ValueError("profile shape")
                    Profile._validate(row["kind"], row["choice"], row["status"])
                with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as out:
                    json.dump((rows + self.profile.pending)[-LIMIT:], out)
                os.replace(out.name, self.path)
                self.profile.pending.clear()
        except (OSError, ValueError, RecursionError):
            self.search.record("profile-save-skipped")

    def select(self, chunk, default, invalid):
        language = "lean" if chunk.path.endswith(".lean") else "py"
        allowed = (
            FORMATS
            if self.allow_patch
            and language == "py"
            and len(chunk.old.splitlines()) >= 10
            else FORMATS[:2]
        )
        reason = None
        if (
            self.last
            and self.last[0] == chunk
            and (invalid or self.last[2] == "truncated")
        ):
            _, previous, reason = self.last
            if self.patch_recovery and language == "py":
                allowed = FORMATS
                if previous == "body":
                    # Break an uninformative tie with a structurally different
                    # edit. Learned evidence for another format can override it.
                    default = "patch"
            allowed = tuple(k for k in allowed if k != previous)
        elif self.patch_recovery and language == "py":
            # A single successful edit is weak evidence for changing the
            # first proposal on a different definition.
            recent = [
                r
                for r in self.profile.rows
                if r["kind"] == language and r["choice"] == "patch"
            ][-8:]
            if sum(r["status"] == "valid" for r in recent) >= 2:
                allowed = FORMATS
        result = self.profile.choose(language, default, allowed)
        self.search.record(
            "profile-choice",
            language=language,
            default=default,
            selected=result,
            reason=reason,
        )
        return result, reason

    async def observe(self, call, kind, choice, chunk=None):
        wire = None
        if self.transport and kind != "module-py":
            wire = "text-api" if self.profile.prefer_text(kind) else "default-api"
            self.search.record("profile-transport", language=kind, selected=wire)
        token = draft_text_transport.set(wire == "text-api")
        try:
            answer = await call()
        except SecurityViolation:
            raise
        except (ValueError, OutputBudgetExceeded) as exc:
            if isinstance(exc, BudgetExceeded) and not isinstance(exc, OutputBudgetExceeded):
                raise
            status = (
                "truncated"
                if isinstance(exc, OutputBudgetExceeded)
                else "schema"
                if isinstance(exc, ValidationError)
                else "invalid"
            )
            if chunk is not None:
                self.last = (chunk, choice, status)
            self.note(kind, choice, status)
            if wire:
                self.note(kind, wire, status)
            raise
        finally:
            draft_text_transport.reset(token)
        if wire:
            self.note(kind, wire, "valid")
        if chunk is not None:
            self.last = None
        self.note(kind, choice, "valid")
        return answer

    def note(self, kind, choice, status):
        self.profile.observe(kind, choice, status)
        self.search.record(
            "profile-sample", language=kind, choice=choice, status=status
        )
