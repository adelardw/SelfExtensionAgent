"""Checked ownership rewrites between worker turns. Subscriptions never confer ownership."""

from collections import defaultdict, deque

from .context import memory_items
from .retained import available
from .swarm import visible

HINT = (
    "\nOnly for public finished read-only groups. Use context action=swarm to obtain version. "
    "Action=reparent id=<worker> root=<new parent> version=<version> moves its subtree. "
    "Returned reports stay unverified. Use bridge root=<source> query=<topic> for one public report instead."
)


def depths(parents, limit):
    """Check the final parent function in linear time, with '' representing root's self edge."""
    if parents.get("main") != "" or "" in parents or limit < 0:
        raise ValueError("Invalid root")
    children = defaultdict(list)
    for child, parent in parents.items():
        if child != "main":
            if parent not in parents:
                raise ValueError("Missing owner")
            children[parent].append(child)
    result = {"main": 0}
    queue = deque(["main"])
    while queue:
        owner = queue.popleft()
        for child in children[owner]:
            if result[owner] >= limit:
                raise ValueError("Depth limit")
            result[child] = result[owner] + 1
            queue.append(child)
    if len(result) != len(parents):
        raise ValueError("Ownership cycle")
    return result


def plan(parents, changes, limit):
    """A proposal can refer to an old sibling. Check the combined patch, never edges in isolation."""
    if not changes or "main" in changes or not changes.keys() <= parents.keys():
        raise ValueError("Invalid ownership patch")
    return depths(parents | changes, limit)


def _report(o, node, board):
    # A new owner may only receive the already published part of a worker's result.
    return next(
        (
            item
            for item in reversed(board)
            if item.get("author") == node.id
            and item.get("kind") == "mind-" + node.mode
            and item.get("text") == node.memory.summary[:1400]
            and item.get("evidence") == node.memory.evidence[-8:]
            and item.get("files") == node.memory.files
            and o.ws.board.valid(item, o.ws)
        ),
        None,
    )


def reparent(o, actor, args):
    """Single writer per session. No await between checking a revision and atomic persistence."""
    from .minds import WorkingMemory

    s, c = o.scheduler, o.control
    nodes = s.nodes
    version = args.get("version")
    if type(version) is not int or version != s.topology_version:
        raise ValueError("Stale topology. Read the current swarm view.")
    if (
        not s.config.get("swarm_topology")
        or actor.advisory
        or actor.override
        or actor.status in {"released", "done", "partial", "interrupted", "error"}
        or not {"resume_agent", "context"} <= actor.tools
        or c.execution != "auto"
        or c.pending
        or c.pause
        or c.expired()
        or c.is_cancelled(actor.id)
    ):
        raise ValueError("Regrouping unavailable")
    scope = visible(nodes, actor.id)
    source, target = args.get("id"), args.get("root")
    if (
        not isinstance(source, str)
        or not isinstance(target, str)
        or source not in scope
        or source == actor.id
        or target not in scope
        or nodes[source].parent == target
    ):
        raise ValueError("Choose different owners inside this public subtree")
    child, dest = nodes[source], nodes[target]
    old = child.parent
    before = {k: n.parent for k, n in nodes.items()}
    limit = int(s.config.get("max_depth", 3))
    if depths(before, limit) != {k: n.depth for k, n in nodes.items()}:
        raise ValueError("Invalid input depths")
    after = plan(before, {source: target}, limit)
    # Include hidden descendants when checking the move. A filtered view is insufficient.
    moved = {source}
    for node in sorted(nodes.values(), key=lambda n: n.depth):
        if node.parent in moved:
            moved.add(node.id)
    boundary = moved | {target, old}
    ancestors = c.ancestors(target) | c.ancestors(source)
    agents = o.supervisor.agents
    if (
        not moved <= scope.keys()
        or any(agents[k].get("parent", "") != n.parent for k, n in nodes.items())
        or any(moved.intersection(n.inbox) for n in nodes.values())
        or ancestors.intersection(o.branches.snapshots)
        or not {"resume_agent", "context"} <= dest.tools
        or not dest.binding.width
        or not child.ceiling <= dest.ceiling
        or c.instructions(old) != c.instructions(target)
    ):
        raise ValueError("Incompatible owner or instruction scope")
    # Require identical effective bindings, including descendant catalogue, effort and limits.
    binding = s.harnesses.bind(
        dest.binding,
        child.mode,
        child.ceiling,
        child.context,
        child.binding.group,
        child.binding.agent,
    )
    if binding != child.binding:
        raise ValueError("Harness change requires a fresh inspection")
    board = memory_items(o.ws.board.path, strict=True)
    reports = {}
    for key in boundary:
        n = nodes[key]
        if (
            n.selecting
            or n.potential
            or n.inbox
            or n.needs_followup
            or n.archive
            or key in c._inflight
            or key in o.branches.snapshots
            or o.branches.pending(key)
            or n.checks_for_returns
        ):
            raise ValueError("Resolve work before regrouping")
        if key == actor.id:
            continue
        if (
            not available(o, nodes[n.parent], n, require_budget=False)
            or n.memory.validate(o.ws)["stale_files"]
            or len(n.memory.evidence) > 8
            or not (report := _report(o, n, board))
        ):
            raise ValueError(
                "Require completed read-only workers with current public reports"
            )
        reports[key] = report
    # Source, destination and intervening owners must be quiescent within the actor's scope.
    for key in (c.ancestors(old) | c.ancestors(target)) & scope.keys() - {actor.id}:
        if nodes[key].status != "done" or key in c._inflight or c.is_cancelled(key):
            raise ValueError("Busy owner chain")

    previous = [(nodes[k], nodes[k].depth) for k in moved]
    memories = {k: nodes[k].memory for k in moved}
    try:
        child.parent = target
        agents[source]["parent"] = target
        for n, _ in previous:
            n.depth = agents[n.id]["depth"] = after[n.id]
            # Clear inherited and private working sets when changing owner. No copied chat.
            report = reports[n.id]
            n.memory = WorkingMemory(
                inherited={
                    "parent": n.parent,
                    "context": n.context,
                    "scope": "Regrouped public result. Reinspect before reuse.",
                },
                summary=report["text"],
                evidence=list(report["evidence"]),
                files=dict(report["files"]),
            )
        s.topology_version = version + 1
        s.persist()
    except BaseException:
        child.parent = old
        agents[source]["parent"] = old
        for n, d in previous:
            n.depth = agents[n.id]["depth"] = d
            n.memory = memories[n.id]
        s.topology_version = version
        raise
    o.inspections = {k: v for k, v in o.inspections.items() if v["id"] not in boundary}
    result = {
        "id": source,
        "previous": old,
        "owner": target,
        "size": len(moved),
        "version": s.topology_version,
    }
    o.supervisor.event(actor.id, "subtree-moved", **result)
    return result


def bridge(o, node, ws, group, args):
    """One-use cross-group pull. No subscription, automatic forwarding or access to private notes."""
    from .coordination import terms
    from .swarm import concepts, ranked, short

    root, query = args.get("root"), args.get("query")
    if (
        not o.config.get("swarm_topology")
        or node.advisory
        or node.status == "released"
        or not root
        or root == node.id
        or not isinstance(query, str)
        or not query.strip()
        or len(query) > 400
        or "read" not in node.tools
    ):
        raise ValueError("Request a public source group and a short topic")
    topic = terms(query)
    matches = [
        (r, ())
        for r in reversed(memory_items(ws.board.path, strict=True))
        if r.get("author") in group
        and r["author"] != node.id
        and not group[r["author"]].advisory
        and topic & concepts(r)
        and ws.board.valid(r, ws)
    ]
    best = next(ranked(matches, topic), None)
    result = short(best) if best else None
    o.supervisor.event(
        node.id, "report-bridge", source=root, report=best["id"] if best else None
    )
    return {
        "report": result,
        "scope": "One public observation. Recheck evidence before use.",
    }
