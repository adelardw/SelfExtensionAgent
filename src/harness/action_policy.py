"""Finite choices for the recursive swarm. No extra inference or access to grading data."""

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Room:
    tokens: int
    workers: int
    seconds: float

    @classmethod
    def read(cls, owner):
        budget = owner.policy.budget
        deadline = owner.control.deadline_at
        return cls(
            max(0, budget.packet()["remaining"] - owner.parent_reserve),
            min(owner.scheduler.remaining, budget.auxiliary_left),
            max(0, deadline - time.time() - 12)
            if deadline is not None
            else float("inf"),
        )


@dataclass(frozen=True)
class Option:
    value: float
    tokens: int = 0
    workers: int = 0
    seconds: int = 0


def rank(record, stage, room, options):
    """Use marginal opportunity cost, with a hard feasibility gate before ranking.

    Values are ordinal heuristics, not probabilities. Only auxiliary work is
    charged here. Main-loop integration and provider fees have their own gates.
    """
    scores = {}
    excluded = {}
    for action, option in options.items():
        ratios = []
        for field in ("tokens", "workers", "seconds"):
            need, left = getattr(option, field), getattr(room, field)
            if need > left:
                excluded[action] = field
                break
            ratios.append(need / left if left else 0)
        else:
            scores[action] = round(option.value - 0.26 * max(ratios), 5)
    selected = max(scores, key=scores.get, default=None)
    record(
        "swarm-choice",
        stage=stage,
        selected=selected,
        scores=scores,
        excluded=excluded,
        tokens=room.tokens,
        workers=room.workers,
        seconds=int(room.seconds) if room.seconds != float("inf") else None,
    )
    return selected


HINTS = {
    "continue": "Use the current evidence and make progress on the next unmet requirement.",
    "switch": "Change approach with think. Keep verified facts and name the failed assumption.",
    "context": "Retrieve the specific missing interface or diagnostic before editing.",
    "experiment": "Run a minimal distinguishing experiment against the uncertain assumption.",
    "docs": "Check the relevant API in primary documentation. Keep project data private.",
    "tool": "Isolate the recurring computation in a tested project helper. Use synthetic examples.",
    "delegate": "Delegate one independent question with a bounded deliverable and acceptance check.",
    "subswarm": "Delegate independent questions as separate branches. Share only contracts and witnesses.",
    "verify": "Check the current revision against the remaining requirements.",
    "compose": "Reconcile the pending result with the current interface and rerun affected checks.",
    "recover": "Inspect the last failed step and current diff before retrying. Preserve successful changes.",
    "stop": "Finish if the deliverable satisfies the request and all gates are clear.",
}


def allowed(schema):
    actions, tools = set(), set()
    for branch in schema.model_json_schema()["oneOf"]:
        properties = branch["properties"]
        kind = properties["action"]["const"]
        actions.add(kind)
        if kind == "tool":
            tools.update(properties["tool"]["enum"])
    return actions, tools


def advise(
    search,
    packet,
    tools,
    actions,
    choice,
    turns,
    stalls,
    allow_web,
    *,
    offers=None,
    decision=None,
    deadline=None,
):
    """Rank actor suggestions alongside prevalidated local actions from the caller."""
    from src.coding.swarm_space import route

    def record(kind, **row):
        if search:
            search.record(kind, **row)
        if decision is not None:
            decision.update(row)

    if not search:
        # Local actions remain eligible even when the worker budget is zero.
        seconds = (
            max(0, deadline - time.time() - 12)
            if deadline is not None
            else float("inf")
        )
        options = {"continue": Option(0.44), **(offers or {})}
        action = rank(record, "turn", Room(0, 0, seconds), options)
        return action, HINTS.get(action, "")
    o = search.o
    failure = packet.get("active_failure") or {}
    failed = failure.get("status") == "observed_failure"
    diagnosed = route(packet)
    proposals = bool(packet.get("pending_proposals") or packet.get("swarm_partial"))
    checked = packet.get("verified") and not any(
        packet.get(key)
        for key in (
            "completion_blockers",
            "missing_checks",
            "failed_checks",
            "human_action",
        )
    )
    repeated = stalls >= 2 or choice["failed_checks"] >= 2
    options = {"continue": Option(0.44)}
    if "finish" in actions and checked and not proposals and not failed:
        options["stop"] = Option(1.0)
    if (
        "check" in tools
        and packet.get("checks")
        and not checked
        and (
            packet.get("phase") == "verify"
            or failure.get("source_changed_since_failure")
        )
    ):
        options["verify"] = Option(0.99)
    if proposals and tools & {"accept", "reject", "read", "diff"}:
        options["compose"] = Option(0.92)
    if failed and tools & {"read", "diff", "edit", "write"}:
        options["recover"] = Option(0.61 if repeated else 0.81)
    if turns >= 3:
        if tools & {"context", "read", "grep", "search"} and not packet.get(
            "inspected_content"
        ):
            options["context"] = Option(
                0.58 if packet.get("project_guidance_files") or failed else 0.35
            )
        if repeated and "think" in tools:
            options["switch"] = Option(0.72)
        if "experiment" in tools and (failed or diagnosed.name == "measure"):
            options["experiment"] = Option(0.79 if repeated else 0.59)
        if (
            "make_tool" in tools
            and repeated
            and failure.get("tool") in {"experiment", "math", "use_tool"}
        ):
            options["tool"] = Option(0.87)
        if (
            failed
            and allow_web
            and "web" in tools
            and any(
                x in str(failure.get("output", "")).lower()
                for x in (
                    "unexpected keyword",
                    "attributeerror",
                    "deprecated",
                    "api version",
                )
            )
        ):
            options["docs"] = Option(0.9)
        if (
            "delegate" in actions
            and choice["width"]
            and (
                failed or repeated or choice["pairs"] or len(packet.get("plan", [])) > 1
            )
        ):
            cost = max(3000, choice["estimated_worker_tokens"])
            value = 0.54 + min(0.32, max(0, choice["gain"]))
            options["delegate"] = Option(value, cost, 1, 15)
            if (
                choice["width"] > 1
                and choice["breadth"] > 1
                and (len(packet.get("plan", [])) > 1 or choice["pairs"])
            ):
                options["subswarm"] = Option(value + 0.1, 2 * cost, 2, 30)
    if offers:
        options.update(offers)
    action = rank(record, "turn", Room.read(o), options)
    return action, HINTS.get(action, "")
