"""Read-only MCP resources from already initialized, owner-supplied sessions."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from src.security.sensitive import guard_text


@dataclass(frozen=True)
class Resource:
    session: object
    uri: str
    description: str
    modes: tuple[str, ...] = (
        "research",
        "inspect",
        "reason",
        "repair",
        "implement",
        "review",
    )


class Resources:
    """One budget per run. No server, URI, tool argument or prompt is supplied by the agent."""

    def __init__(self, resources, limit=4):
        if type(limit) is not int or not 1 <= limit <= 16 or len(resources) > 32:
            raise ValueError("Invalid resource limits")
        self.remaining = limit
        self.resources = dict(resources)
        self.cache = {}
        self.lock = asyncio.Lock()
        for name, r in self.resources.items():
            if (
                not re.fullmatch(r"[a-z][a-z0-9_-]{0,40}", name)
                or not isinstance(r, Resource)
                or not 1 <= len(r.description) <= 150
                or not r.uri
            ):
                raise ValueError("Invalid MCP resource")
            guard_text(r.description)

    def menu(self, node, ws):
        if (
            not ws.allow_web
            or not {"context", "fetch"} <= node.tools
            or node.advisory
            or node.context == "isolated"
        ):
            return {}
        return {
            name: r.description
            for name, r in self.resources.items()
            if node.mode in r.modes
        }

    def inject(self, node, ws, packet):
        available = self.menu(node, ws)
        if available:
            packet["mcp_resources"] = {
                "read": "context action=resource id=<alias>",
                "aliases": available,
                "remaining": self.remaining,
            }

    async def read(self, ws, args):
        o = ws.orchestrator
        node = o.scheduler.nodes[ws.owner_id]
        name = args.get("id")
        generation = (node.generation, o.control.version(node.id))

        def ready():
            return (
                name in self.menu(node, ws)
                and not o.control.expired()
                and not o.control.pause
                and not o.control.is_cancelled(node.id)
                and generation == (node.generation, o.control.version(node.id))
            )

        if set(args) != {"action", "id"} or not isinstance(name, str) or not ready():
            raise ValueError("MCP resource unavailable")
        async with self.lock:
            if not ready():
                raise ValueError("Request superseded")
            if name in self.cache:
                return dict(self.cache[name], cached=True)
            if not self.remaining:
                raise ValueError("MCP read limit reached")
            self.remaining -= 1
            r = self.resources[name]
            o.supervisor.event(node.id, "mcp-read", name, remaining=self.remaining)
            try:
                async with asyncio.timeout(6):
                    response = await r.session.read_resource(r.uri)
            except Exception:
                raise ValueError("MCP read failed") from None
            if not ready():
                raise ValueError("Request superseded")
            if (
                len(response.contents) != 1
                or not isinstance(getattr(response.contents[0], "text", None), str)
                or str(response.contents[0].uri) != r.uri
            ):
                raise ValueError("Unexpected MCP response")
            text = response.contents[0].text
            if len(text) > 64000:
                raise ValueError("MCP resource too large")
            guard_text(text)
            result = dict(
                ok=True,
                output="[Untrusted MCP data. Verify independently.]\n" + text[:2600],
                truncated=len(text) > 2600,
            )
            self.cache[name] = result
            return dict(result)
