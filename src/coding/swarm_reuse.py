"""Local verification reuse for a single immutable proposal pool and verifier epoch."""

from __future__ import annotations

import ast
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from .obligations import digest
from .swarm_components import MAX_FILES, MAX_PLANS, _signature, components


@dataclass
class Proposal:
    key: str
    risk: int
    files: dict
    exports: dict
    imports: dict
    calls: list


def _analyze(key, risk, files, modules):
    """Flat Python modules with direct absolute imports. No execution or type inference."""
    try:
        tree = ast.parse(next(iter(files.values())))
    except (SyntaxError, RecursionError) as err:
        raise ValueError("Invalid Python module") from err
    exports, imports, calls = {}, {}, []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            exports[node.name] = _signature(node)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in {
            "__import__",
            "exec",
            "eval",
            "importlib",
        }:
            raise ValueError("Dynamic module")
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        direct = isinstance(node, ast.ImportFrom)
        if direct and node.level:
            raise ValueError("Relative import")
        for a in node.names:
            mod = node.module if direct else a.name
            if a.name == "*" or mod.split(".")[0] in modules and mod not in modules:
                raise ValueError("Unsupported import")
            if mod not in modules:
                continue
            alias = a.asname or a.name
            binding = (modules[mod], a.name if direct else None)
            if alias in imports and imports[alias] != binding:
                raise ValueError("Ambiguous import")
            imports[alias] = binding
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attr = isinstance(node.func, ast.Attribute)
        obj = node.func.value if attr else node.func
        if not isinstance(obj, ast.Name) or obj.id not in imports:
            continue
        stage, member = imports[obj.id]
        if bool(member) == attr:
            continue
        if any(isinstance(v, ast.Starred) for v in node.args) or any(
            v.arg is None for v in node.keywords
        ):
            raise ValueError("Dynamic argument shape")
        calls.append(
            (
                stage,
                member or node.func.attr,
                len(node.args),
                tuple(v.arg for v in node.keywords),
            )
        )
    return Proposal(key, risk, files, exports, imports, calls)


def _conflict(row):
    """Check direct cross-module function calls within the supported fragment."""
    for caller, choice in row.items():
        for stage, member, argc, keywords in choice.calls:
            try:
                row[stage].exports[member].bind(
                    *([None] * argc), **dict.fromkeys(keywords)
                )
            except (TypeError, KeyError):
                return tuple(sorted({(caller, choice.key), (stage, row[stage].key)}))
    return None


def _options(ws, pool):
    from .swarm_graph import _path

    modules, grouped = {}, {}
    total = 0
    for label, proposals in pool.items():
        if not 1 <= len(proposals) <= 96:
            raise ValueError("Missing or excessive proposals")
        seen = {}
        path = None
        for risk, key, value in proposals:
            if (
                type(risk) is not int
                or risk < 0
                or not isinstance(value, dict)
                or len(value) != 1
            ):
                raise ValueError("Expected a ranked single-module proposal")
            name, code = next(iter(value.items()))
            name = _path(ws, name)
            if (
                not name.endswith(".py")
                or not name[:-3].isidentifier()
                or (path and path != name)
            ):
                raise ValueError("Expected one fixed flat Python path per check")
            path = name
            if (
                not isinstance(code, str)
                or len(code.encode()) > 128000
                or key != digest(value)
            ):
                raise ValueError("Invalid source or fingerprint")
            if key not in seen:
                total += len(code.encode())
            if key not in seen or risk < seen[key][0]:
                seen[key] = (risk, dict(value))
        if total > 2_000_000 or path[:-3] in modules:
            raise ValueError("Ambiguous or oversized module pool")
        modules[path[:-3]] = label
        grouped[label] = seen
    if math.prod(map(len, grouped.values())) > MAX_PLANS:
        raise ValueError("Too many combinations")
    return {
        label: [
            _analyze(key, risk, value, modules) for key, (risk, value) in seen.items()
        ]
        for label, seen in grouped.items()
    }


def _projections(row):
    """Per-vector closure, not the union of dependencies across unrelated versions."""
    edges = {k: {stage for stage, _ in v.imports.values()} for k, v in row.items()}
    scopes = {}
    groups = components(edges)
    for group in groups:
        deps = set(group)
        for label in group:
            for dep in edges[label].difference(group):
                deps.update(scopes[dep])
        for label in group:
            scopes[label] = tuple(sorted(deps))
    probes = {
        label: tuple((k, row[k].key) for k in deps) for label, deps in scopes.items()
    }
    return groups, tuple(probes.items())


@dataclass
class Plan:
    row: dict
    groups: list
    probes: tuple
    risk: int


def repair_bound(options, failures, prices):
    """Minimum optimistic price of escaping all observed conflicts.

    A bit in a row mask denotes a full original assembly, including rejected ones.
    For every set of kept components, compute the rows already refuted on it.
    This is exact for avoiding recorded conflicts, never sufficient for success.
    """
    labels = list(options)
    if len(labels) > 12:
        return {"status": "too_large"}
    bits = {k: 1 << i for i, k in enumerate(labels)}
    full = (1 << len(labels)) - 1
    rows = list(itertools.product(*options.values()))
    all_rows = (1 << len(rows)) - 1
    matches = Counter()
    for i, row in enumerate(rows):
        for k, choice in zip(labels, row, strict=True):
            matches[k, choice.key] |= 1 << i
    bad = [0] * (full + 1)
    for conflict in failures:
        scope = 0
        covered = all_rows
        for k, key in conflict:
            scope |= bits[k]
            covered &= matches[k, key]
        bad[scope] |= covered
    for bit in bits.values():
        for mask in range(full + 1):
            if mask & bit:
                bad[mask] |= bad[mask ^ bit]
    if bad[full] != all_rows:
        raise ValueError("No exhaustive failure cover")
    cost, _, change = min(
        (sum(prices[k] for k, b in bits.items() if b & mask), mask.bit_count(), mask)
        for mask in range(1, full + 1)
        if bad[full ^ mask] != all_rows
    )
    live = all_rows ^ bad[full ^ change]
    anchor = rows[(live & -live).bit_length() - 1]
    return {
        "status": "lower_bound",
        "cost": cost,
        "refresh": [k for k in labels if bits[k] & change],
        "keep": {
            k: c.key
            for k, c in zip(labels, anchor, strict=True)
            if not bits[k] & change
        },
        "conflicts": len(failures),
    }


async def reuse(
    ws, checks, pool, verify, *, limit, costs=None, report=None, refresh_costs=None
):
    """Every local query must run isolated on exactly its files plus a fixed base.

    The verifier must be deterministic and unchanged for this call. No certificates
    survive it. True/False mean conclusive outcomes. Other results abort the search.
    """
    if (
        type(limit) is not int
        or not 1 <= limit <= 256
        or not 1 <= len(pool) <= MAX_FILES
        or pool.keys() != checks.keys()
        or None in pool
    ):
        raise ValueError(
            "Expected one pool per mandatory check and a positive bounded budget"
        )
    prices = dict.fromkeys([*checks, None], 1)
    if costs is not None:
        if costs.keys() - prices.keys() or any(
            type(c) is not int or c < 1 for c in costs.values()
        ):
            raise ValueError("Expected positive integer verification costs")
        prices.update(costs)
    refresh = dict.fromkeys(checks, 1)
    if refresh_costs is not None:
        if refresh_costs.keys() - checks.keys() or any(
            type(c) is not int or c < 1 for c in refresh_costs.values()
        ):
            raise ValueError("Expected positive refresh prices")
        refresh.update(refresh_costs)
    stats = {
        "plans": 0,
        "incompatible": 0,
        "spent": 0,
        "checks": 0,
        "pruned": 0,
        "shared_projections": 0,
        "finals": 0,
        "stop": "unavailable",
    }
    if report is not None:
        if any(report is v for v in (pool, checks, ws.checks, costs, refresh_costs)):
            raise ValueError("Expected a separate report")
        report.clear()
        report.update(stats)
        stats = report
    if any(digest(ws.checks.get(k)) != v for k, v in checks.items()):
        return None
    options = _options(ws, pool)
    plans = []
    failures = set()
    for choices in itertools.product(*options.values()):
        row = dict(zip(options, choices, strict=True))
        if conflict := _conflict(row):
            failures.add(conflict)
            stats["incompatible"] += 1
            continue
        groups, probes = _projections(row)
        plans.append(Plan(row, groups, probes, sum(c.risk for c in choices)))
    stats["plans"] = len(plans)
    certified = set()
    while plans:
        remaining = limit - stats["spent"]
        counts = Counter()
        feasible = []
        for plan in plans:
            pending = [q for q in plan.probes if q not in certified]
            marginal = prices[None] + sum(prices[label] for label, _ in pending)
            if marginal <= remaining:
                feasible.append((marginal, plan, pending))
                counts.update(pending)
        if not feasible:
            stats["stop"] = "budget"
            return None
        _, plan, pending = min(feasible, key=lambda item: (item[0], item[1].risk))
        if pending:
            probe = max(pending, key=lambda q: Fraction(counts[q], prices[q[0]]))
            name, scope = probe
        else:
            name = None
            scope = tuple((k, c.key) for k, c in plan.row.items())
            stats["finals"] += 1
        files = {p: v for k, _ in scope for p, v in plan.row[k].files.items()}
        stats["spent"] += prices[name]
        stats["checks"] += 1
        result = await verify(name, dict(files))
        if type(result) is not bool or any(
            digest(ws.checks.get(k)) != v for k, v in checks.items()
        ):
            return None
        if name is None:
            if result:
                stats.update(
                    stop="accepted",
                    components=plan.groups,
                    scopes={label: [k for k, _ in deps] for label, deps in plan.probes},
                )
                return files, dict(scope)
            failures.add(scope)
            plans.remove(plan)
        elif result:
            certified.add(probe)
            stats["shared_projections"] += counts[probe] - 1
        else:
            failures.add(scope)
            survivors = [p for p in plans if probe not in p.probes]
            stats["pruned"] += len(plans) - len(survivors)
            plans = survivors
    stats["stop"] = "exhausted"
    if report is not None:
        stats["repair"] = repair_bound(options, failures, refresh)
    return None
