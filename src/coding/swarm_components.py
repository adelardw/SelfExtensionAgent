"""Conservative source boundaries and bounded composition. Never import a proposal."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass

MAX_FILES = 32
MAX_PLANS = 512


def components(edges):
    """SCCs in dependency order. A unit is never split across a cycle."""
    if len(edges) > MAX_FILES or any(
        set(deps) - edges.keys() for deps in edges.values()
    ):
        raise ValueError("Invalid dependency graph")
    pending = set(edges)
    reach = {k: {k, *deps} for k, deps in edges.items()}
    for k in sorted(edges):
        for deps in reach.values():
            if k in deps:
                deps.update(reach[k])
    result = []
    while pending:
        for name in sorted(pending):
            unit = {k for k in reach[name] if name in reach[k]}
            if not (reach[name] & pending) - unit:
                result.append(tuple(sorted(unit)))
                pending -= unit
                break
    return result


def _signature(node):
    """Parameter binding without evaluating any annotation, default or source."""
    p = inspect.Parameter
    args = node.args
    params = []
    for group, kind in (
        (args.posonlyargs, p.POSITIONAL_ONLY),
        (args.args, p.POSITIONAL_OR_KEYWORD),
    ):
        params.extend(p(a.arg, kind) for a in group)
    for i in range(len(args.defaults)):
        pos = len(params) - 1 - i
        params[pos] = params[pos].replace(default=None)
    if args.vararg:
        params.append(p(args.vararg.arg, p.VAR_POSITIONAL))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(
            p(arg.arg, p.KEYWORD_ONLY, default=p.empty if default is None else None)
        )
    if args.kwarg:
        params.append(p(args.kwarg.arg, p.VAR_KEYWORD))
    return inspect.Signature(params)


@dataclass
class Module:
    actor: str
    source: str
    definitions: dict
    lines: dict
    imports: dict


def _parse(actor, source):
    if not isinstance(source, str) or len(source.encode()) > 16000:
        return None
    tree = ast.parse(source)
    definitions, lines, imports = {}, {}, {}
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                key = alias.asname or alias.name.split(".")[0]
                if key == "*" or key in imports:
                    return None
                imports[key] = ast.dump(node)
            continue
        if (
            not isinstance(node, ast.FunctionDef)
            or node.name in definitions
            or node.decorator_list
            or getattr(node, "type_params", ())
        ):
            return None
        definitions[node.name] = node
        lines[node.name] = ast.get_source_segment(source, node)
    if not 2 <= len(definitions) <= MAX_FILES or definitions.keys() & imports.keys():
        return None
    if sum(1 for _ in ast.walk(tree)) > 3000:
        return None
    return Module(actor, source, definitions, lines, imports)


def _references(fn):
    for n in ast.walk(fn):
        if isinstance(
            n, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)
        ):
            raise TypeError("Unknown binding")
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id in {"eval", "exec", "globals", "locals", "__import__", "vars"}:
                raise ValueError("Dynamic lookup")
            yield n.id


def _bindable(fn, definitions):
    for n in ast.walk(fn):
        if not (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in definitions
        ):
            continue
        if any(isinstance(v, ast.Starred) for v in n.args) or any(
            v.arg is None for v in n.keywords
        ):
            return False
        try:
            _signature(definitions[n.func.id]).bind(
                *n.args, **{v.arg: v.value for v in n.keywords}
            )
        except (ValueError, TypeError):
            return False
    return True


def _join(base, donor, unit):
    for k in unit:
        old, new = base.definitions[k], donor.definitions[k]
        if ast.dump(old.args) != ast.dump(new.args) or (
            old.returns and ast.dump(old.returns)
        ) != (new.returns and ast.dump(new.returns)):
            return None
        for loaded in _references(new):
            if donor.imports.get(loaded) != base.imports.get(loaded):
                return None
            if loaded in donor.definitions and loaded not in base.definitions:
                return None
    defs = base.definitions | {k: donor.definitions[k] for k in unit}
    if not all(_bindable(fn, defs) for fn in defs.values()):
        return None
    lines = base.source.splitlines(keepends=True)
    for key in sorted(unit, key=lambda k: base.definitions[k].lineno, reverse=True):
        old = base.definitions[key]
        lines[old.lineno - 1 : old.end_lineno] = [donor.lines[key] + "\n"]
    result = "".join(lines)
    if len(result.encode()) > 16000:
        return None
    parsed = _parse("", result)
    if not parsed or any(
        ast.dump(parsed.definitions[k]) != ast.dump(v) for k, v in defs.items()
    ):
        return None
    return result


def replacements(parent, others, failure="", *, limit=32):
    """Rank the least disruptive compatible swaps, grouping mutual calls.

    Return None on unsupported input. An empty list means no plausible splice.
    A diagnostic can rank a candidate but cannot certify or eliminate a solution.
    """
    import re

    try:
        base = _parse(*parent)
        if not base:
            return None
        names = base.definitions.keys()
        peers = [
            d
            for pair in others[:4]
            if (d := _parse(*pair)) and d.definitions.keys() == names
        ]
        if not peers:
            return None
        edges = {k: set() for k in names}
        for mod in (base, *peers):
            for name, fn in mod.definitions.items():
                edges[name].update(names & set(_references(fn)))
        groups = components(edges)
        hits = set(re.findall(r"\b[A-Za-z_]\w*\b", failure[-1000:])) & names
        options = []
        seen = set()
        for peer in peers:
            for unit in groups:
                if all(
                    ast.dump(base.definitions[k]) == ast.dump(peer.definitions[k])
                    for k in unit
                ):
                    continue
                merged = _join(base, peer, unit)
                if not merged or merged in seen:
                    continue
                seen.add(merged)
                size = sum(len(peer.lines[k].encode()) for k in unit)
                downstream = {
                    k
                    for k, v in edges.items()
                    if k not in unit and v.intersection(unit)
                }
                score = (not hits.intersection(unit), len(downstream), size)
                options.append((score, peer.actor, unit, merged))
        return sorted(options, key=lambda row: row[0])[:limit]
    except (ValueError, TypeError, KeyError, SyntaxError, RecursionError):
        return None


def repair_focus(source, diagnostic):
    """Short hint for a fresh proposal. A test name never establishes locality."""
    import re

    try:
        base = _parse("", source)
        if not base:
            return None
        names = base.definitions.keys()
        hits = names & set(re.findall(r"\b[A-Za-z_]\w*\b", diagnostic[-1000:]))
        if len(hits) != 1:
            return None
        edges = {k: names & set(_references(fn)) for k, fn in base.definitions.items()}
        group = next(g for g in components(edges) if hits.intersection(g))
        inputs = set().union(*(edges[k] for k in group)).difference(group)
        if len(group) + len(inputs) > 8 or any(len(n) > 48 for n in (*group, *inputs)):
            return None
        return {"suspect": list(group), "direct_inputs": sorted(inputs)}
    except (ValueError, TypeError, SyntaxError, KeyError, RecursionError):
        return None
