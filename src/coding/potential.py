"""Optional read-only hypotheses owned by one parent, outside the live team."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import Counter

from src.security.sensitive import guard_text

from .coordination import Allocation, context_for, files, terms
from .decision import Branch

LIMIT = 1000
PAGE = 3
MODES = {"auto", "inspect", "reason", "plan", "review", "research"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def key(branch):
    return digest(
        [
            branch.mode,
            " ".join(branch.task.split()),
            branch.context,
            branch.harness,
            branch.subswarm,
        ]
    )


def scope(o, parent):
    # Automatic changes of the parent's thinking profile do not change its goal.
    ws = o.workspaces.get(parent.id) or o.readviews.get(parent.id) or o.ws
    return digest(
        [
            o.ws.directory.name,
            parent.id,
            parent.task,
            parent.context,
            o.control.instructions(parent.id),
            ws.revision,
            o.scheduler.harnesses.digest,
        ]
    )


def check(branch):
    if (
        branch.mode not in MODES
        or branch.tools
        or branch.profile
        or not branch.task.strip()
        or len(branch.task.encode()) > 1024
    ):
        raise ValueError("Optional assignments require a short read-only question")
    guard_text(branch.task)


def restore(data):
    if data is None:
        return {}
    if not isinstance(data, dict) or len(data) > LIMIT:
        raise ValueError("Invalid candidate inventory")
    for identifier, spec in data.items():
        branch = Branch.model_validate(spec)
        check(branch)
        if key(branch) != identifier:
            raise ValueError("Damaged candidate assignment")
    return data


def admit(o, parent, branches):
    """Validate a batch before changing any state. No model or workspace allocation."""
    if len(branches) > 64:
        raise ValueError("At most 64 questions per batch")
    avoid = {
        " ".join(o.scheduler.nodes[mid].task.split())
        for mid in o.control.ancestors(parent.id)
        if mid in o.scheduler.nodes
    }
    epoch = scope(o, parent)
    fresh = parent.potential_epoch == epoch
    choices = dict(parent.potential) if fresh else {}
    for branch in branches:
        check(branch)
        if " ".join(branch.task.split()) in avoid:
            raise ValueError("Specify a narrower question")
        o.scheduler.harnesses.bind(
            parent.binding,
            branch.mode,
            frozenset(),
            context_for(parent, branch),
            branch.subswarm,
            branch.harness,
        )
        choices.setdefault(key(branch), branch.model_dump())
    total = sum(
        len(n.potential) for n in o.scheduler.nodes.values() if n.id != parent.id
    )
    if total + len(choices) > LIMIT:
        raise ValueError("Candidate limit reached. Clear obsolete alternatives first.")
    parent.potential = choices
    parent.potential_epoch = epoch
    o.scheduler.persist()


def tokens(text):
    # Preserve order for adjacent terms and split identifiers in code questions.
    return re.findall(
        r"[^\W_]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).casefold()
    )


def relevance(query, documents):
    """Cold-start topical utility. Rare terms and adjacent pairs carry more weight."""
    q = tokens(query)
    pairs = set(itertools.pairwise(q))
    words = set(q)
    freq = Counter(w for doc in documents for w in set(doc))
    count = len(documents)
    mean = max(1, sum(map(len, documents)) / max(1, count))
    idf = {w: math.log(1 + (count - freq[w] + 0.5) / (freq[w] + 0.5)) for w in words}
    for doc in documents:
        tf = Counter(doc)
        norm = 1.2 * (0.25 + 0.75 * len(doc) / mean)
        score = sum(
            idf[w] * tf[w] * 2.2 / (tf[w] + norm)
            for w in sorted(words.intersection(tf))
        )
        for a, b in sorted(pairs.intersection(itertools.pairwise(doc))):
            score += min(idf[a], idf[b])
        yield score


def choices(o, parent):
    """The score estimates topical coverage per token, never correctness."""
    if not parent.potential or scope(o, parent) != parent.potential_epoch:
        return []
    policy = Allocation(o.scheduler.nodes.values())
    ws = o.workspaces.get(parent.id) or o.readviews.get(parent.id) or o.ws
    # Condition on the latest explicit observation and on prior assignments only.
    recent = parent.memory.observations[-1:]
    cue = json.dumps(recent, ensure_ascii=False)[:800]
    prior = {}
    for child in o.scheduler.nodes.values():
        if child.parent == parent.id and child.status in {"done", "released"}:
            prior.setdefault(
                (child.initial_mode or child.mode, child.context), set()
            ).update(terms(child.task))
    ranked = []
    docs = [tokens(spec["task"]) for spec in parent.potential.values()]
    scores = relevance(parent.task + " " + cue, docs)
    for (identifier, spec), score in zip(parent.potential.items(), scores, strict=True):
        b = policy.assign(Branch.model_validate(spec), web=ws.allow_web)
        topic = terms(b.task)
        novelty = topic - prior.get((b.mode, context_for(parent, b)), set())
        target = files(b.task)
        gain = (1 + score) * (1 + len(novelty) / max(1, len(topic)))
        if target & parent.memory.files.keys():
            gain += 0.5
        cost = policy.estimate(b.mode)
        ranked.append((identifier, b, cost, gain / cost))
    return sorted(ranked, key=lambda entry: -entry[3])


def preview(o, parent):
    if not parent.potential or not o.config.get("potential_workers"):
        return {}
    ranked = choices(o, parent)
    if not ranked:
        return {"stale": len(parent.potential)}
    return {
        "count": len(ranked),
        "top": [
            {
                "id": i[:12],
                "mode": b.mode,
                "task": b.task[:100],
                "estimate_tokens": cost,
            }
            for i, b, cost, _ in ranked[:PAGE]
        ],
    }


def clear(parent):
    parent.potential = {}
    parent.potential_epoch = ""


def allowance(o, parent):
    remaining = o.delegation_status(parent)["worker_tokens_left"]
    budget = getattr(o.harness, "token_budget", None)
    if budget:
        remaining = max(
            0, min(remaining, budget.packet()["remaining"] - budget.token_floor)
        )
        if (
            budget.call_limit and budget.auxiliary_left == 0
        ) or budget.usd + budget.pending_usd + max(
            o.parent_usd, budget.usd_floor
        ) >= budget.usd_limit:
            remaining = 0
    return remaining


async def dispatch(o, parent, turn, branches):
    """One optional worker per selection. Normal delegate gates remain authoritative."""
    c = o.control
    if (
        not o.config.get("potential_workers")
        or c.execution != "auto"
        or c.pending
        or c.pause
        or c.expired()
        or c.is_cancelled(parent.id)
        or parent.advisory
        or parent.status in {"released", "done", "partial", "interrupted", "error"}
        or parent.selecting
        or not o.delegation_ready(parent)
    ):
        raise ValueError("Optional delegation unavailable")
    if turn.role in {"implement", "repair", "verify"}:
        raise ValueError("Optional scheduling only accepts read-only questions")
    if turn.schedule == "locate":
        if branches or turn.subswarm != "inherit":
            raise ValueError("File search takes a question without explicit branches")
        from .file_options import locate

        return await locate(o, parent, turn)
    if turn.schedule not in {"queue", "select", "clear"}:
        raise ValueError("Unknown scheduling action")
    if turn.schedule == "clear":
        if branches:
            raise ValueError("Clear does not accept new questions")
        clear(parent)
        o.scheduler.persist()
        return [{"status": "cleared"}]
    if branches:
        admit(o, parent, branches)
    elif turn.schedule == "queue":
        raise ValueError("Queue requires optional branches")
    if turn.schedule == "queue":
        return [{"status": "potential", "count": len(parent.potential)}]
    left = allowance(o, parent)
    affordable = [r for r in choices(o, parent) if left is None or r[2] <= left]
    selected = affordable[0] if affordable else None
    if len(affordable) > 1 and getattr(o, "selector", None) is not None:
        from .selector import resolve
        selected = await resolve(o, parent, affordable)
    if not selected:
        return [
            {
                "status": "unstarted",
                "reason": "No current affordable candidate. Continue directly.",
            }
        ]
    identifier, branch, cost, _ = selected
    parent.selecting = True
    try:
        # Removing the item before scheduler.group persists the new node ensures
        # a crash cannot leave both an executable option and its interrupted child.
        spec = parent.potential.pop(identifier)
        before = o.scheduler.counter
        try:
            result = await o.delegate(turn.task, parent=parent.id, branches=[branch])
        except BaseException:
            if o.scheduler.counter == before:
                parent.potential[identifier] = spec
            raise
        if not any(r.get("id") for r in result):
            parent.potential[identifier] = spec
        else:
            o.supervisor.event(
                parent.id,
                "candidate-selected",
                identifier[:12],
                estimated_tokens=cost,
                remaining=len(parent.potential),
            )
        return result
    finally:
        parent.selecting = False
        o.scheduler.persist()
