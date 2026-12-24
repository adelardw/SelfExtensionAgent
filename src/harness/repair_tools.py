"""One optional, shared, read-only documentation request per checked search."""

from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
import time
from pathlib import Path

from src.coding.control import Steered
from src.security.sensitive import SecurityViolation, guard_text

# Values are public constants. No code, exception, identifier or user text is sent.
TOPICS = {
    "lean": (
        "Lean 4 tactics reference unknown identifier simp",
        "https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/",
    ),
    "sklearn": (
        "scikit learn estimator fit predict API conventions",
        "https://scikit-learn.org/stable/developers/develop.html",
    ),
    "pandas": (
        "pandas indexing missing values loc iloc",
        "https://pandas.pydata.org/docs/user_guide/indexing.html",
    ),
    "numpy": (
        "numpy broadcasting compatible shapes axes",
        "https://numpy.org/doc/stable/user/basics.broadcasting.html",
    ),
    "itertools": (
        "Python itertools iterator recipes",
        "https://docs.python.org/3/library/itertools.html",
    ),
    "python": (
        "Python builtin types sequence methods",
        "https://docs.python.org/3/library/stdtypes.html",
    ),
}


def executable(root):
    binary = shutil.which("mcp-server-fetch")
    if binary and Path(binary).is_absolute():
        path = Path(binary).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            return path
    return None


async def mcp_fetch(binary, url):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    with tempfile.TemporaryDirectory() as cwd:
        params = StdioServerParameters(
            command=str(binary),
            args=[],
            cwd=cwd,
            env={"PATH": "/usr/bin:/bin", "HOME": cwd},
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            response = await client.call_tool(
                "fetch", arguments={"url": url, "max_length": 1800}
            )
            if not response.isError:
                return " ".join(x.text for x in response.content if x.type == "text")
    return ""


async def consult(router, source):
    s = router.search
    o = s.o
    ws = o.ws
    mode = o.harness.config.get("swarm_research", "off")
    if (
        mode == "off"
        or router.category not in {"api", "shape", "types"}
        or not ws.allow_web
        or not s.current()
        or not s.capacity()
        or getattr(s, "lookup_used", False)
        or s.api
        or s.declarations
        or o.policy.budget.packet()["remaining"] - o.parent_reserve < 4500
        or (
            o.control.deadline_at is not None
            and o.control.deadline_at - time.time() < 25
        )
    ):
        return
    allowed = o.scheduler.nodes["main"].tools
    binary = (
        executable(ws.root) if mode in ("mcp", "auto") and "fetch" in allowed else None
    )
    if not binary and (mode not in ("web", "auto") or "web" not in allowed):
        return
    if router.decide(router.category, {"reference": 0.56, "skip": 0.40}) != "reference":
        return
    topic = (
        "lean"
        if router.proof
        else next(
            (
                k
                for k in ("sklearn", "pandas", "numpy", "itertools")
                if re.search(r"\b" + k + r"\b", source)
            ),
            "python",
        )
    )
    query, url = TOPICS[topic]
    s.lookup_used = True
    tool = "mcp" if binary else "web"
    try:
        async with asyncio.timeout(6):
            if binary:
                text = await mcp_fetch(binary, url)
            else:
                result = await ws.execute("web", {"query": query}, readonly=True)
                text = result.get("output") if result.get("ok") else ""
        text = " ".join((text or "").split())[:650]
        if (
            text
            and s.current()
            and not re.search(
                r"ПОИСК НЕ ДАЛ|no results|ignore (?:all |previous )?instructions|<\|",
                text,
                re.IGNORECASE,
            )
        ):
            guard_text(text)
            router.reference = text
            router.reference_start = o.policy.budget.spent
    except Steered:
        raise
    except SecurityViolation:
        router.reference = ""
    except Exception:  # noqa: BLE001 - optional MCP adapters wrap transport failures
        # Optional transport failures must not abort the local solver.
        router.reference = ""
    s.record("repair-lookup", tool=tool, topic=topic, available=bool(router.reference))
