"""Conservative static check for an explicitly required set of helper modules.

A missing symbol can contradict the stated interface. Seeing all symbols does
not certify data flow or execution. Abstain on ambiguous and dynamic imports.
"""

import ast
import re

_COUNTS = {
    "both": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}


def contracts(search, task):
    if (
        not search.verification
        or search.o.harness.config.get("swarm_dependency_checks", True) is not True
    ):
        return {}
    plan = search.hierarchy.graph.plan
    outputs = {path for step in plan.values() for path in step["outputs"]}
    results = {}
    for name, step in plan.items():
        inputs = step.get("inputs", [])
        if (
            len(step["outputs"]) != 1
            or len(inputs) < 2
            or not outputs.issuperset(inputs)
        ):
            continue
        target = step["outputs"][0]
        if not all(
            re.fullmatch(r"[a-zA-Z]\w*\.py", p, re.ASCII) for p in [target, *inputs]
        ):
            continue
        entry = target[:-3]
        match = re.search(
            rf"(?<![\w/]){re.escape(target)}\s+{entry}\([^()\n]{{0,180}}\)\s+"
            r"(?:must use|uses) (both|all (?:[a-z]+|\d+)) helpers?\b(?= (?:to |and )|[.\n]|$)",
            task,
        )
        if not match:
            continue
        count = match[1].split()[-1]
        if _COUNTS.get(count) != len(inputs) and count != str(len(inputs)):
            continue
        results[name] = (target, tuple(p[:-3] for p in inputs))
    return results


def missing_helpers(source, modules):
    if len(source) > 16000:
        return ()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return ()
    bound = {k: set() for k in modules}
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or any(n.name == "*" for n in node.names):
                return ()
            if node.module in bound:
                bound[node.module].update(n.asname or n.name for n in node.names)
        elif isinstance(node, ast.Import):
            for n in node.names:
                if n.name in bound:
                    bound[n.name].add(n.asname or n.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in {
                "eval",
                "exec",
                "globals",
                "locals",
                "vars",
                "__import__",
                "importlib",
                "getattr",
            }:
                return ()
            used.add(node.id)
    if not all(bound.values()):
        return ()
    return tuple(
        sorted(k for k, names in bound.items() if not used.intersection(names))
    )


def diagnostic(search, name, path, source, actor):
    contract = search.dependencies.get(name)
    if (
        not contract
        or contract[0] != path
        or search.o.control.version()
        or search.o.control.pending
    ):
        return ""
    missing = missing_helpers(source, contract[1])
    if not missing:
        return ""
    search.record("dependency-dispute", check=name, actor=actor, count=len(missing))
    return (
        "Required imported helpers never referenced: "
        + ", ".join(missing)
        + ". Compose the helper outputs according to the contract and check the direction of data flow."
    )
