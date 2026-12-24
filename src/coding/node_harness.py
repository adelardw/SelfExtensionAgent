"""Reviewed per-group and per-node harness bindings. Never import code from a task."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.security.integrity import require_integrity
from src.security.sensitive import guard_text

from .project_tools import ACTIONS, _run
from .worktools import TOOLS


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    strategy: str = Field(default="", max_length=640)
    driver: Literal["native", "js"] = "native"
    modes: list[Literal["review","implement","reason","repair"]] = Field(default_factory=list,max_length=4)
    program: str = Field(default="", max_length=4096)
    tools: list[str] | None = Field(default=None, max_length=64)
    context: Literal["auto", "isolated", "shared"] = "auto"
    effort: Literal["auto", "low", "medium", "high"] = "auto"
    turns: int | None = Field(default=None, ge=1, le=128)
    width: int | None = Field(default=None, ge=0, le=10000)
    context_bytes: int | None = Field(default=None, ge=1024, le=1000000)
    children: list[str] | None = Field(default=None, max_length=32)


@dataclass(frozen=True)
class Binding:
    group: str
    agent: str
    children: frozenset[str]
    width: int
    turns: int
    context_bytes: int
    effort: str
    strategies: tuple
    # Authority and isolation are applied permanently at node creation.
    ceiling: frozenset
    context: str


class Registry:
    """A closed operator catalogue. Names in a model response can only narrow authority."""

    def __init__(self, config):
        raw = config.get("node_harnesses", {})
        if not isinstance(raw, dict) or len(raw) > 31:
            raise ValueError("invalid node_harnesses catalogue")
        self.recipes = {"native": Recipe()}
        self.enabled = bool(raw)
        for key, data in raw.items():
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", key)
                or key in {"native", "inherit"}
            ):
                raise ValueError("invalid harness name")
            spec = Recipe.model_validate(data)
            if set(spec.tools or []) - set(TOOLS) - set(ACTIONS):
                raise ValueError("unknown harness tool")
            if (
                (spec.driver == "js") != bool(spec.program)
                or spec.program
                and not re.match(r"\s*function\s+solve\s*\(", spec.program)
            ):
                raise ValueError("js drivers require function solve(data)")
            guard_text(spec.strategy + "\n" + spec.program)
            self.recipes[key] = spec
        for spec in self.recipes.values():
            if set(spec.children or []) - self.recipes.keys():
                raise ValueError("unknown child harness")
        self.defaults = config.get("harness_by_mode", {})
        self.root = config.get("root_harness", "native")
        if (
            not isinstance(self.defaults, dict)
            or set(self.defaults.values()) - self.recipes.keys()
            or self.root not in self.recipes
        ):
            raise ValueError("invalid root or mode harness")
        # Automatic selection is opt-in. A JS driver always requires explicit
        # assignment. The native fallback is also subject to child permissions.
        self.adaptive=config.get("adaptive_harnesses",False)
        if type(self.adaptive) is not bool:
            raise ValueError("Invalid adaptive_harnesses")
        self.candidates = ("native", *(name for name,r in sorted(self.recipes.items()) if r.modes and r.driver=="native"))
        if self.adaptive and len(self.candidates)<2:
            raise ValueError("Provide approved native alternatives with modes")
        self.digest = hashlib.sha256(
            json.dumps([raw, self.defaults, self.root]+(["adaptive-v1"] if self.adaptive else []), sort_keys=True).encode()
        ).hexdigest()
        self.width = max(0, int(config.get("max_branches", 3)))
        self.turns = max(0, int(config.get("mind_turns", 12)))

    def bind(self, parent, mode, ceiling, context, group="inherit", agent="inherit"):
        allowed = parent.children if parent else frozenset(self.recipes)
        if group == "inherit":
            group = (
                (
                    parent.group
                    if parent.group in allowed
                    else ("native" if "native" in allowed else None)
                )
                if parent
                else self.root
            )
        if group is None and allowed:
            group = min(allowed)
        if group not in allowed:
            raise ValueError("group harness unavailable")
        g = self.recipes[group]
        if agent == "inherit":
            agent = self.defaults.get(mode, group) if parent else group
            if agent not in allowed:
                agent = group
        if agent not in allowed or (
            g.children is not None and agent != group and agent not in g.children
        ):
            raise ValueError("agent harness unavailable")
        a = self.recipes[agent]
        width = parent.width if parent else self.width
        turns = parent.turns if parent else self.turns
        target = parent.context_bytes if parent else 1000000
        strategies = []
        for key in dict.fromkeys((group, agent)):
            item = self.recipes[key]
            if item.children is not None:
                allowed &= frozenset(item.children)
            if item.tools is not None:
                ceiling &= frozenset(item.tools)
            if item.width is not None:
                width = min(width, item.width)
            if item.turns is not None:
                turns = min(turns, item.turns)
            if item.context_bytes:
                target = min(target, item.context_bytes)
            if item.strategy:
                strategies.append(item.strategy)
            if item.context == "isolated" or context == "auto":
                context = item.context
        if not allowed:
            width = 0
        if context == "isolated":
            ceiling -= {"share", "learn", "project_note"}
        return Binding(
            group,
            agent,
            allowed,
            width,
            turns,
            target,
            a.effort if a.effort != "auto" else g.effort,
            tuple(strategies),
            ceiling,
            context,
        )

    def attach(self, node, parent=None, group="inherit", agent="inherit"):
        if parent and parent.context == "isolated":
            node.context = "isolated"
        node.binding = self.bind(
            parent.binding if parent else None,
            node.mode,
            node.ceiling,
            node.context,
            group,
            agent,
        )
        node.context = node.binding.context
        node.ceiling = node.binding.ceiling
        if node.selection is not None:
            node.selection &= node.ceiling

    def options(self, node):
        if not self.enabled or not node.binding.width:
            return ()
        return tuple(sorted(node.binding.children))

    def tags(self, node):
        if not self.enabled:
            return {}
        return {
            "subswarm": node.binding.group,
            "harness": node.binding.agent,
            "harness_digest": self.digest,
        }

    def instructions(self, node):
        if not self.enabled:
            return ""
        b = node.binding
        text = "\n".join(b.strategies)
        menu = self.options(node)
        if menu:
            text += (
                "\nOptional delegate.subswarm sets a group policy, branches[].harness selects a worker. Allowed: "
                + ", ".join(menu)
                + "."
            )
        return "\n" + text if text else ""

    async def drive(self, node, packet, schema, supervisor):
        """Only explicit actions. No paths to a host interpreter, model client or tools."""
        if not self.enabled or self.recipes[node.binding.agent].driver == "native":
            return None
        require_integrity()
        # Stable, bounded wire format, no parent transcripts or provider history.
        data = {
            "v": 1,
            "task": node.task,
            "mode": node.mode,
            "tools": packet["capabilities"],
            "remaining_turns": packet["remaining_turns"],
            "can_delegate": packet["delegation_gate"]["ready"],
            "children": self.options(node),
            "observations": node.memory.observations[-2:],
            "steering": [m["text"] for m in packet["human_steering"]],
            "kind": "action",
            "checks": list(packet.get("checks", {})),
            "checks_passed": packet.get("checks_passed", []),
            "verified": packet.get("verified", False),
        }
        if packet.get("untrusted_notes"):
            data["untrusted_notes"]=packet["untrusted_notes"]
        if packet.get("project_tools"):
            data["project_tools"]=packet["project_tools"]
        if node.context != "isolated":
            data["reports"] = packet.get("cooperation", {}).get("recent_findings", [])[
                :2
            ]
            data["handoff"] = node.memory.inherited.get("parent_summary", "")[:600]
        return await self.proposal(node, data, schema, supervisor)

    async def proposal(self, node, data, schema, supervisor):
        if not self.enabled or self.recipes[node.binding.agent].driver == "native":
            return None
        require_integrity()
        body = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(body.encode()) > min(16384, node.binding.context_bytes):
            supervisor.event(node.id, "driver-fallback", "packet limit")
            return None
        guard_text(body)
        try:
            (proposal,) = await _run(self.recipes[node.binding.agent].program, [data])
            if proposal is None:
                supervisor.event(node.id, "driver-fallback", "requested")
                return None
            if not isinstance(proposal, dict):
                raise TypeError("invalid driver output")
            guard_text(json.dumps(proposal, ensure_ascii=False))
            turn = schema.model_validate(proposal)
            supervisor.event(
                node.id,
                "driver-action",
                getattr(turn, "action", "candidate"),
                harness=node.binding.agent,
            )
            return turn
        except (ValueError, TypeError):
            supervisor.event(node.id, "driver-rejected", "invalid or unavailable")
            raise ValueError("invalid or unavailable custom harness action") from None
