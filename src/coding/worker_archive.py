"""Owner-controlled eviction of the bounded read window. No cross-worker access."""

import hashlib
import json
import re
from pathlib import Path

from src.security.sensitive import guard_text

from .retained import available

LIMIT = 256 * 1024


def location(o, node) -> Path:
    root = o.ws.directory
    if not re.fullmatch(r"mind-[0-9]+", node.id) or root.is_symlink():
        raise ValueError("Invalid archive owner")
    path = root / ("window-" + node.id + ".json")
    if path.is_symlink():
        raise ValueError("Unsafe worker archive")
    return path


def load(o, node):
    path = location(o, node)
    try:
        if path.stat().st_size > LIMIT:
            raise ValueError("Oversized worker archive")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != node.archive:
            raise ValueError("Worker archive changed")
        packet = json.loads(data)
        if (
            packet["id"] != node.id
            or packet["generation"] != node.generation
            or packet["session"] != o.ws.directory.name
            or not isinstance(packet["reads"], dict)
        ):
            raise ValueError("Wrong archive scope")
        return packet["reads"]
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("Unavailable worker archive") from exc


def discard(o, node):
    if node.archive:
        location(o, node).unlink(missing_ok=True)
        node.archive = ""


def shrink(o, parent, child_id, action):
    from .harness import _atomic

    child = o.scheduler.nodes.get(str(child_id))
    if (
        action not in {"archive", "forget"}
        or child is None
        or parent.status == "released"
        or "context" not in parent.tools
        or child.parent != parent.id
        or child.status != "done"
        or "resume_agent" not in parent.tools
        or (
            action == "archive"
            and not available(o, parent, child, require_budget=False)
        )
        or (
            action == "forget"
            and (
                o.control.execution != "auto"
                or o.control.pending
                or o.control.pause
                or o.control.expired()
                or o.control.is_cancelled(child.id)
                or child.advisory
                or child.context == "isolated"
                or not child.retained
            )
        )
        or child.selecting
    ):
        raise ValueError("Expected an idle resumable direct child")
    if action == "archive":
        if child.archive or not child.memory.reads:
            raise ValueError("No current read window to archive")
        payload = json.dumps(
            {
                "id": child.id,
                "session": o.ws.directory.name,
                "generation": child.generation,
                "reads": child.memory.reads,
            },
            ensure_ascii=False,
        )
        guard_text(payload)
        data = payload.encode()
        if len(data) > LIMIT:
            raise ValueError("Read window exceeds archive limit")
        path = location(o, child)
        _atomic(path, data)
        child.archive = hashlib.sha256(data).hexdigest()
    else:
        discard(o, child)
    child.memory.reads.clear()
    child.memory.observations.clear()
    o.supervisor.agents[child.id].update(
        context=[], reasoning="", output="", actions=[], receipt={}
    )
    o.supervisor.event(child.id, "worker-" + action)
    o.scheduler.persist()
    return {
        "id": child.id,
        "status": child.status,
        "read_window": "archived" if child.archive else "forgotten",
    }
