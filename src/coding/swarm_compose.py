"""Bounded composition of isolated proposals. Every yield still needs the live verifier."""

from __future__ import annotations

import re
from collections import deque

from .swarm_components import replacements
from .swarm_evidence import _RULE, lean_binders


def witness_plans(declarations, goal, limit=2):
    """Join existential witnesses to a downstream lemma using a common conclusion.

    Only direct binder matches are attempted. The kernel checks name resolution, types,
    unification, rewrites and the exact theorem. No model or arbitrary command as solver.
    """
    header = goal.rsplit("theorem ", 1)[-1].split(":= by", 1)[0].strip()
    name = re.match(r"[\w.']+\s+", header)
    parsed = lean_binders(header[name.end() :]) if name else None
    if not parsed or not parsed[1].startswith("∃") or limit < 1:
        return
    local, conclusion = parsed

    def symbols(expr):
        return set(re.findall(r"[A-Za-z_][\w.']*", expr)) - {
            "Nat",
            "List",
            "Bool",
            "Type",
            "true",
            "false",
        }

    rules = []
    for row in re.split(r"\n(?=\S)", declarations):
        m = _RULE.match(row)
        if not m:
            continue
        decl = lean_binders(row[m.end() :])
        if decl:
            rules.append((m[1], *decl))
    bridges = [r for r, _, c in rules if "↔" in c][:3]
    for producer, args, produced in rules:
        if not produced.startswith("∃") or not set(args) <= set(local):
            continue
        targets = symbols(conclusion) - symbols(produced) - set(local)
        consumers = [
            (len(targets & symbols(c)), name)
            for name, _, c in rules
            if "↔" not in c and "∃" not in c and targets & symbols(c)
        ]
        for _, consumer in sorted(consumers, reverse=True):
            hints = list(bridges)
            if ".any " in produced or ".any " in conclusion:
                hints.append("List.any_eq_true")
            if ".length" in conclusion:
                hints.append("List.take_length")
            body = (
                f"  obtain ⟨swWitness, swFacts⟩ := {producer} {' '.join(args)}\n"
                "  refine ⟨swWitness, ?_⟩\n"
                "  try rcases swFacts with ⟨swLeft, swRight⟩\n"
                f"  iterate 6 (first | assumption | apply And.intro | apply {consumer} | skip)\n"
                f"  all_goals simp_all only [{', '.join(hints)}]\n"
            )
            yield (producer, consumer, *bridges), body
            limit -= 1
            if limit == 0:
                return


async def combine_python(search, limit=4):
    """Beam of one incumbent per verified prefix. No transposition across target files.

    Prefer a new combination of a stronger partial solution to blind retries.
    Scores only order previews. Each splice starts again at the FIRST check.
    """
    ranked = sorted(
        search.failed, key=lambda row: search.progress[row[0]], reverse=True
    )
    donors = [(actor, source) for actor, source, _ in ranked[:4]]
    queue = deque(donors)
    best = max((s[0] for s in search.progress.values()), default=0)
    attempts = 0
    while queue and attempts < limit:
        parent, base = queue.popleft()
        failure = next((msg for actor, _, msg in search.failed if actor == parent), "")
        index = search.progress[parent][0]
        if index < len(search.checks):
            failure += " " + search.checks[index]
        options = replacements(
            (parent, base), [(a, s) for a, s in donors if a != parent], failure
        )
        for (_, dependents, size), peer, unit, merged in options or ():
            if search.digest_seen(merged):
                continue
            actor = f"mix-{attempts}" if not getattr(search, "feedback", False) else f"mix-{len(search.seen)}"
            attempts += 1
            search.record(
                "crossover",
                actor=actor,
                parent=parent,
                donor=peer,
                unit=unit[0][:80],
                component_size=len(unit),
                direct_dependents=dependents,
                transfer_bytes=size,
            )
            await search.evaluate(actor, merged)
            if search.passing or attempts >= limit:
                return
            progress = search.progress.get(actor, (0,))[0]
            if progress > best:
                best = progress
                queue.appendleft((actor, merged))
                break


async def compose_stages(plan, pool, verify, *, limit=32):
    """Bounded depth-first search over an already topologically sorted stage plan.

    The caller supplies immutable proposals and an isolated, trusted async verifier.
    Each proposal covers one whole stage and has (risk count, source digest, value).
    Earlier successes only order proposals. Always check the newly assembled prefix.
    A final check sees the entire bundle. No partial result grants completion.
    """
    from .obligations import digest

    if not plan or set(plan) != set(pool) or not 1 <= limit <= 256:
        raise ValueError(
            "Expected alternatives for each stage and a positive bounded budget"
        )
    stages = list(plan)
    alternatives = {}
    for i, name in enumerate(stages):
        if not set(plan[name]["needs"]) <= set(stages[:i]):
            raise ValueError("Expected topological order")
        if len(pool[name]) > 96:
            raise ValueError("Too many alternatives")
        seen = set()
        options = []
        for risk, key, value in sorted(pool[name], key=lambda item: item[0]):
            if not isinstance(risk, int) or risk < 0 or digest(value) != key:
                raise ValueError("Invalid proposal")
            if (
                not isinstance(value, dict)
                or set(value) != set(plan[name]["outputs"])
                or any(
                    not isinstance(text, str) or len(text.encode()) > 128000
                    for text in value.values()
                )
            ):
                raise ValueError("Mismatched or oversized stage")
            if key not in seen:
                options.append((key, dict(value)))
                seen.add(key)
        if not options:
            return None
        alternatives[name] = options

    async def visit(i, files, trace):
        nonlocal limit
        if i == len(stages):
            if limit < 1:
                return None
            limit -= 1
            if await verify(None, dict(files)) is True:
                return files, trace
            return None
        name = stages[i]
        for key, value in alternatives[name]:
            if limit < 1:
                break
            limit -= 1
            candidate = files | value
            if await verify(name, dict(candidate)) is True:
                result = await visit(i + 1, candidate, trace | {name: key})
                if result is not None:
                    return result
        return None

    return await visit(0, {}, {})
