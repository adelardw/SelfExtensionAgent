"""Reopen an ordinary read-only worker for a distinct, bounded follow-up."""

from __future__ import annotations

import asyncio
import hashlib

from .context import capture_evidence, evidence_valid
from .control import Steered
from .coordination import conflicts_with, context_for, files
from .decision import Branch

MUTATING = frozenset({"write", "edit", "run", "accept", "register_check"})
MAX_FOLLOWUPS = 3


def question_key(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def eligible(owner, node):
    """No implicit conversion of a one-shot search/critic callback to a worker."""
    return (
        node.parent
        and not node.advisory
        and node.context != "isolated"
        and not node.ceiling & MUTATING
        and "check" not in node.tools
        and node.id not in owner.branches.snapshots
        and node.id not in owner.branches.proposals
        and not node.override
        and not node.inbox
        and not node.needs_followup
        and not owner.branches.pending(node.id)
        and len(node.questions) < MAX_FOLLOWUPS + 1
    )


def retain(owner, node):
    node.retained = None
    if not eligible(owner, node) or not node.memory.summary:
        return
    try:
        # Match the evidence window persisted in minds.json.
        ids = node.memory.evidence[-12:]
        node.retained = {
            "evidence": ids,
            "evidence_refs": capture_evidence(owner.ws, ids),
            "steering": owner.control.version(node.id),
            "generation": node.generation,
            "revision": node.workspace.revision,
        }
    except (OSError, ValueError):
        return


def available(owner, parent, node, *, require_budget=True):
    saved = node.retained
    workspace = (
        owner.workspaces.get(parent.id) or owner.readviews.get(parent.id) or owner.ws
    )
    if not (
        isinstance(saved, dict)
        and saved.get("revision") == workspace.revision
        and isinstance(saved.get("evidence_refs"), dict)
        and saved["evidence_refs"].get("origin") == owner.ws.directory.name
        and node.status == "done"
        and node.parent == parent.id
        and "resume_agent" in parent.tools
        and eligible(owner, node)
        and not owner.control.is_cancelled(node.id)
        and not owner.control.pending
        and not owner.control.pause
        and not owner.control.expired()
        and owner.control.execution == "auto"
        and saved.get("steering") == owner.control.version(node.id)
        and saved.get("generation") == node.generation
        and saved.get("evidence") == node.memory.evidence[-12:]
    ):
        return False
    budget = getattr(owner.harness, "token_budget", None)
    if (
        require_budget
        and budget
        and (
            (budget.call_limit and budget.auxiliary_left == 0)
            or budget.packet()["remaining"]
            <= max(owner.parent_reserve, budget.token_floor)
            or budget.usd + budget.pending_usd + max(owner.parent_usd, budget.usd_floor)
            >= budget.usd_limit
        )
    ):
        return False
    return evidence_valid(owner.ws, saved)


def reopen(owner, parent, node, args, ws):
    text = args.get("instructions")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
        raise ValueError("Provide a distinct follow-up question of 1..1000 characters")
    if args.get("profile") and args["profile"] != node.mode:
        raise ValueError("Completed workers retain their original scope")
    validation = node.memory.validate(ws)
    if (
        not available(owner, parent, node)
        or validation["stale_files"]
        or not validation["evidence_present"]
    ):
        raise ValueError("Unavailable or stale worker. Reinspect current sources.")
    if context_for(parent, Branch(mode=node.mode, task=text, tools=[])) == "isolated":
        raise ValueError("An independent check requires a fresh isolated branch")
    key = question_key(text)
    prior = node.questions or [question_key(node.task)]
    if key in prior or any(
        key == question_key(owner.scheduler.nodes[mid].task)
        for mid in owner.control.ancestors(parent.id)
        if mid in owner.scheduler.nodes
    ):
        raise ValueError("Reuse the existing result for this question")
    strategy = args.get("memory", "auto")
    if strategy not in ("auto", "summary", "keep", "focused"):
        raise ValueError("Expected auto, summary, keep or focused")
    targets = files(text)
    if strategy == "focused" and not targets:
        raise ValueError("Name the files to keep")
    if strategy == "auto":
        unrelated = (
            targets
            and (node.memory.reads or node.archive)
            and not conflicts_with(
                targets, node.memory.files.keys() | node.memory.reads.keys()
            )
        )
        strategy = "summary" if unrelated else "keep"
    from .worker_archive import discard, load

    if node.archive:
        if strategy in {"keep", "focused"}:
            node.memory.reads = load(owner, node)
        discard(owner, node)
    from .potential import clear

    clear(node)
    if strategy == "focused":
        node.memory.reads = {k: v for k, v in node.memory.reads.items() if k in targets}
        node.memory.observations.clear()
    if strategy == "summary":
        node.memory.reads.clear()
        node.memory.observations.clear()
    # Do not let a later profile switch grant new privileges through this path.
    node.ceiling &= node.tools
    # Keep one bounded handoff. Do not mix the new answer into the old inspection cache.
    owner.inspections = {
        k: v for k, v in owner.inspections.items() if v["id"] != node.id
    }
    node.memory.inherited["previous_assignment"] = node.task[:400]
    node.memory.inherited["previous_report_unverified"] = node.memory.summary[:600]
    node.memory.summary = ""
    node.memory.plan = []
    node.task = text.strip()
    node.questions = [*prior, key]
    node.generation += 1
    node.retained = None
    owner.supervisor.agents[node.id]["task"] = node.task
    owner.supervisor.event(
        node.id, "worker-reopened", generation=node.generation, memory=strategy
    )


async def resume(owner, ws, args):
    node = owner.scheduler.nodes.get(str(args.get("id")))
    if node is None or node.parent != ws.owner_id:
        raise ValueError("Only the direct parent may resume its retained child")
    parent = owner.scheduler.nodes[ws.owner_id]
    control = owner.control
    if "resume_agent" not in parent.tools or parent.status == "released":
        raise ValueError("Parent cannot resume workers")
    if node.ceiling & {"write", "edit", "run", "accept"} and not parent.tools & {
        "write",
        "edit",
    }:
        raise ValueError("Resuming a writable child requires current write permission")
    if (
        control.execution == "plan"
        or control.is_cancelled(node.id)
        or control.pause
        or control.expired()
    ):
        raise ValueError(
            "Cannot resume in plan mode, after a pause, deadline or cancellation"
        )
    if node.id in control._inflight or node.status not in {
        "done",
        "partial",
        "interrupted",
        "error",
    }:
        raise ValueError("Child is active or unavailable")
    if owner.branches.proposals.get(node.id, {}).get("status") == "accepted":
        raise ValueError(
            "Accepted work needs a new branch based on current parent source"
        )
    if node.status == "done":
        reopen(owner, parent, node, args, ws)
    else:
        if args.get("profile"):
            mode = str(args["profile"])
            if not owner.scheduler.profiles.contains(mode):
                raise ValueError("Unknown profile")
            if owner.scheduler.profiles.base(mode) in {
                "implement",
                "repair",
            } and not node.ceiling & {"edit", "write"}:
                raise ValueError("Cannot grant write authority on resume")
            owner.scheduler.switch(node.id, mode, override=False)
        node.memory.observations.append(
            {"parent_update": str(args.get("instructions", ""))[:1000]}
        )
    node.status = "running"
    owner.supervisor.agents[node.id]["status"] = "running"
    try:
        owner.scheduler.persist()
        result = await owner.run_mind(node)
        if node.status != "partial":
            node.status = "done"
        return {"id": node.id, "status": node.status, "result": result}
    except (asyncio.CancelledError, Steered):
        node.status = "interrupted"
        raise
    except Exception:
        node.status = "error"
        raise
    finally:
        owner.supervisor.finish(node.id, node.status)
        control.close_inbox(node.id)
        owner.scheduler.persist()


def release(owner, parent, child_id):
    """Drop the live working set. Receipts and project history stay auditable."""
    from .minds import WorkingMemory

    child = owner.scheduler.nodes.get(str(child_id))
    if (
        not child
        or child.parent != parent.id
        or child.status != "done"
        or parent.status == "released"
    ):
        raise ValueError("Expected a completed direct child")
    if (
        "resume_agent" not in parent.tools
        or "context" not in parent.tools
        or owner.control.execution != "auto"
        or owner.control.pending
        or owner.control.pause
        or owner.control.expired()
        or owner.control.is_cancelled(child.id)
        or owner.control.is_cancelled(parent.id)
        or child.id in owner.control._inflight
        or any(child.id in n.inbox for n in owner.scheduler.nodes.values())
        or child.ceiling & MUTATING
        or "check" in child.tools
        or owner.branches.pending(child.id)
        or child.id in owner.branches.snapshots
        or child.id in owner.branches.proposals
        or child.advisory
        or child.inbox
        or child.needs_followup
        or child.override
        or child.context == "isolated"
        or any(
            n.parent == child.id and n.status != "released"
            for n in owner.scheduler.nodes.values()
        )
    ):
        raise ValueError(
            "Resolve dependencies and active work before releasing a worker"
        )
    from .potential import clear
    from .worker_archive import discard

    discard(owner, child)
    clear(child)
    memory = child.memory
    child.memory = WorkingMemory(
        summary=memory.summary[:400],
        evidence=memory.evidence[-4:],
        files=dict(memory.files),
    )
    child.status = "released"
    child.retained = None
    child.questions.clear()
    child.following.clear()
    child.checks_for_returns.clear()
    child.own_evidence.clear()
    child.workspace = None
    view = owner.readviews.pop(child.id, None)
    if view is not None:
        view._scratch.cleanup()
    owner.inspections = {
        k: v for k, v in owner.inspections.items() if v["id"] != child.id
    }
    owner.supervisor.agents[child.id].update(
        context=[], reasoning="", output="", receipt={}, actions=[]
    )
    owner.supervisor.finish(child.id, child.status)
    owner.scheduler.persist()
    return {"id": child.id, "status": child.status, "audit_history_retained": True}
