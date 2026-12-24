"""A short, opt-in file delivery, bound to the initial check and its exact inputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from src.security.sensitive import SecurityViolation


def tree_id(orchestration, path, siblings=()):
    """Same bounded inventory as a checked branch. Unsupported backends abstain."""
    ws = orchestration.ws
    try:
        files = orchestration.branches.files(ws)
        if not ws.inventory_complete or not {path, *siblings} <= files.keys():
            return None
        h = hashlib.sha256()
        for name, data in sorted(files.items()):
            h.update(name.encode() + b"\x00" + hashlib.sha256(data).digest())
        return h.hexdigest()
    except SecurityViolation:
        raise
    except (OSError, ValueError, AttributeError):
        return None


@dataclass(frozen=True)
class Receipt:
    revision: int
    path: str
    check: str
    tree: str
    evidence: str
    siblings: tuple[str, ...] = ()

    @classmethod
    def begin(cls, owner, required, initial, args, *, targets=()):
        ws = owner.ws
        if (
            len(required) != 1
            or not required <= initial
            or args != {"name": next(iter(required))}
            or not ws.changed
            or (targets and set(targets) != ws.changed)
            or (not targets and len(ws.changed) != 1)
            or not ws.revision
            or owner.control.version()
            or ws.browser_runtime
        ):
            return None
        path, *siblings = sorted(ws.changed)
        try:
            if any(
                not ws.path(p).is_file() or ws.path(p) != ws.root / p
                for p in ws.changed
            ):
                return None
        except (ValueError, OSError):
            return None
        tree = tree_id(owner, path, siblings)
        if tree:
            return cls(ws.revision, path, args["name"], tree, "", tuple(siblings))
        return None

    def summary(self, owner, required, failed):
        ws = owner.ws
        control = owner.control
        node = owner.scheduler.nodes["main"]
        if (
            not self.evidence
            or failed
            or required != {self.check}
            or self.check not in ws.passed
            or ws.changed != {self.path, *self.siblings}
            or ws.revision != self.revision
            or ws.verified_revision != self.revision
            or ws.last_check_revision != self.revision
            or owner.critic.config.get("enabled")
            or owner.branches.pending()
            or control.pending
            or control.pause
            or control.version()
            or control.expired()
            or control.execution != "auto"
            or control.is_cancelled("main")
            or node.inbox
            or node.override
            or node.needs_followup
            or ws.attention.pending()
        ):
            return None
        obligations = ws.obligations().packet()
        if (
            obligations["claims"]
            or obligations["requirements"]
            or obligations["issues"]
            or obligations["verification"].get("dispute")
            or tree_id(owner, self.path, self.siblings) != self.tree
        ):
            return None
        changed = f"Изменён файл {self.path}"
        if self.siblings:
            changed = "Изменены файлы " + ", ".join((self.path, *self.siblings))
        return f"{changed}. Проверка {self.check} пройдена на ревизии {self.revision}. Остальные свойства не подтверждены."
