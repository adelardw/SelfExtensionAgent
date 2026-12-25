"""Generate cheap file-inspection alternatives from local paths and declarations."""

import asyncio
import hashlib
import json
import re
from pathlib import Path

from src.security.sensitive import guard_text

from .coordination import Allocation
from .decision import Branch
from .potential import LIMIT, allowance, relevance, scope, tokens

MAX_BYTES = 8_000_000
MAX_FILE = 200_000
DECL = re.compile(r"^(?:async +def|def|class)[ \t]+([a-zA-Z_]\w*)", re.MULTILINE)


def documents(ws, control, owner):
    pool = []
    for path in ws.files():
        if control.pause or control.expired() or control.is_cancelled(owner):
            return {}
        p = Path(path)
        if p.suffix != ".py" or not path.isprintable() or len(path.encode()) > 320:
            continue
        pool.append(path)
    entries = {}
    left = MAX_BYTES
    for name in sorted(pool, key=lambda p: hashlib.sha256(p.encode()).digest())[:LIMIT]:
        if control.pause or control.expired() or control.is_cancelled(owner):
            return {}
        try:
            path = ws.path(name)
            if path.stat().st_size > min(left, MAX_FILE) or not path.is_file():
                continue
            with path.open("rb") as f:
                data = f.read(min(MAX_FILE, left) + 1)
            if len(data) > min(MAX_FILE, left):
                continue
            left -= len(data)
            # Never import, execute or insert the indexed source into a prompt.
            names = DECL.findall(data.decode())
            doc = " ".join(tokens(" ".join([name, *names])))[:1024]
            guard_text(name)
            entries[name] = tokens(doc)
        except (ValueError, OSError):
            continue
    return entries


async def locate(o, parent, turn):
    """Ephemeral alternatives. Materialize a single ordinary inspection."""
    ws = o.workspace(parent)
    needed = {"read", "search", "context"}
    from .harness import Workspace

    if not needed <= parent.tools or type(ws) is not Workspace or len(turn.task) > 800:
        raise ValueError(
            "File delegation needs local source access and a short question"
        )
    guard_text(turn.task)
    if not tokens(turn.task):
        raise ValueError("Specify a question")
    left = allowance(o, parent)
    if left is not None and left < Allocation(o.scheduler.nodes.values()).estimate(
        "inspect"
    ):
        return [{"status": "unstarted", "reason": "No budget for a file inspection."}]
    epoch = scope(o, parent)
    c = o.control
    parent.selecting = True
    try:
        index = await asyncio.to_thread(documents, ws, c, parent.id)
        if (
            not needed <= parent.tools
            or c.pending
            or c.pause
            or c.expired()
            or c.execution != "auto"
            or c.is_cancelled(parent.id)
            or scope(o, parent) != epoch
            or not o.delegation_ready(parent)
        ):
            raise ValueError("Source selection interrupted")
        covered = {
            n.task
            for n in o.scheduler.nodes.values()
            if n.parent == parent.id
            and n.status == "done"
            and n.memory.files
            and not n.memory.validate(ws)["stale_files"]
        }
        best = None
        cost = Allocation(o.scheduler.nodes.values()).estimate("inspect")
        left = allowance(o, parent)
        if left is None or cost <= left:
            for path, score in zip(
                index, relevance(turn.task, list(index.values())), strict=True
            ):
                task = f"Inspect file {json.dumps(path, ensure_ascii=False)} for this question: {turn.task}"
                if (
                    score > 0
                    and task not in covered
                    and (best is None or score > best[0])
                ):
                    best = (score, task)
        o.supervisor.event(
            parent.id, "file-options", candidates=len(index), selected=bool(best)
        )
        if best is None:
            return [
                {
                    "status": "unstarted",
                    "reason": "No funded matching source. Inspect directly.",
                }
            ]
        branch = Branch(mode="inspect", task=best[1], tools=sorted(needed))
        return await o.delegate(turn.task, parent=parent.id, branches=[branch])
    finally:
        parent.selecting = False
