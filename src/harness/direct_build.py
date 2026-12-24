"""One owner draft for explicit new modules. The normal tool loop owns all effects."""

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.coding.coordination import files
from src.coding.swarm_search import Draft
from src.runtime import hitl
from src.security.integrity import protect_agent_write, require_integrity
from src.security.sensitive import guard_text

from .draft_channel import HINT, DraftChannel


@dataclass(frozen=True)
class Target:
    path: str
    entry: str
    check: str
    siblings: tuple[str, ...] = ()


def target(task, checks):
    if len(checks) != 1 or len(task.encode()) > 6000:
        return
    match = re.match(
        r"^\s*(?i:create|write|создай|создать)\s+\x60?([a-zA-Z_][a-zA-Z_0-9]*\.py)\x60?(?=[.,:]?\s|$)",
        task,
    )
    if not match:
        return
    path = match[1]
    if path.lower().startswith(("test_", "conftest.", "__")) or {
        p for p in files(task) if p.endswith(".py")
    } != {path}:
        return
    # Require explicit executable examples in the request itself. Never read or
    # execute examples here. A missing contract falls back to normal discovery.
    imports = re.findall(
        r"(?m)^[ \t]*from[ \t]+"
        + re.escape(Path(path).stem)
        + r"[ \t]+import[ \t]+([a-zA-Z_]\w*)[ \t]*$",
        task,
    )
    if len(imports) != 1 or not re.search(
        r"(?m)^[ \t]*assert[ \t]+" + re.escape(imports[0]) + r"\s*\(", task
    ):
        return
    return Target(path, imports[0], next(iter(checks)))


def available(owner, spec):
    ctl, ws = owner.control, owner.ws
    if (
        not hitl.full_auto()
        or hitl.is_plan()
        or ctl.execution != "auto"
        or ctl.version()
        or ctl.pending
        or ctl.pause
        or ctl.expired()
        or ctl.is_cancelled("main")
        or ws.changed != set(spec.siblings)
        or ws.browser_runtime
        or spec.check not in ws.checks
        or any(spec.path in argv[1:] for argv in ws.checks.values())
    ):
        return False
    require_integrity()
    p = ws.path(spec.path)
    protect_agent_write(p)
    return p == ws.root / spec.path and not p.is_symlink() and not p.exists()


async def propose(search, spec, task, model, effort, schema, environment):
    """Only construct a scoped proposal. Selection, verification and delivery remain separate."""
    from src.coding.control import Steered

    owner = search.o
    if not available(owner, spec):
        raise Steered()
    generation = owner.scheduler.nodes["main"].generation
    packet = json.dumps(
        {"task": task, "file": spec.path, "entry": spec.entry}, ensure_ascii=False
    )
    guard_text(packet)
    focus = (
        f"Only produce {spec.path}, defining {spec.entry}. The task describes multiple modules. "
        "Use absolute imports for dependencies. The harness will assemble all modules. "
        if getattr(owner.harness, "config", {}).get("swarm_steps")
        else ""
    )
    instruction = (
        "Write the requested Python module. The harness writes and tests your proposal. "
        "Derive the general rule from the full specification and check it against every example. "
        "Preserve the signature and exact return semantics. Prefer simple idiomatic Python and "
        "standard library operations. Keep their usual behavior unless specified otherwise. "
        "Do not invent preconditions, type checks, exceptions, special cases or extra parameters. "
        "Include necessary imports. Omit explanations, tests, main programs and Markdown. "
        + focus
        + HINT
        + "\n"
        + environment
    )

    def current():
        return generation == owner.scheduler.nodes["main"].generation and available(
            owner, spec
        )

    channel = search.channel or DraftChannel()
    response = await channel.call(
        lambda: model(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": packet},
            ],
            Draft,
            effort,
        ),
        "text",
        "main",
        search.record,
        current,
    )
    if not current():
        raise Steered()
    text = response.content.rstrip() + "\n"
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError(
            "Invalid source draft. Return to the regular tool loop."
        ) from exc
    entries = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == spec.entry
    ]
    if len(entries) != 1 or len(text.encode()) > 16000:
        raise ValueError("Missing or duplicated entry point or oversized module.")
    guard_text(text)
    turn = schema.model_validate(
        {
            "action": "tool",
            "tool": "write",
            "args": {"path": spec.path, "content": text},
        }
    )
    search.record("direct-draft", size=len(text.encode()))
    return turn
