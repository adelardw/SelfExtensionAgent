"""Finite search over host-defined predicates. Offline, no generated primitives."""

import ast
from pathlib import Path
from tempfile import TemporaryDirectory

from ..run import (
    ALL,
    OBSERVATION,
    ROOT,
    TARGETS,
    TESTS,
    Interface,
    Issue,
    Journal,
    Memory,
    Swarm,
    check,
    engine,
    fingerprint,
    inspect,
    read,
)

HERE = Path(__file__).parent
PRIMITIVES = (
    "isalpha",
    "isalnum",
    "isdigit",
    "isdecimal",
    "isnumeric",
    "isascii",
    "isidentifier",
    "islower",
    "isupper",
    "isspace",
    "istitle",
    "isprintable",
)


def replace_predicate(src, method):
    if method not in PRIMITIVES:
        raise ValueError("unapproved predicate")
    tree = ast.parse(src)
    matches = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "isdigit"
        and isinstance(n.func.value, ast.Name)
        and not n.args
        and not n.keywords
    ]
    if len(matches) != 1:
        return None
    matches[0].func.attr = method
    return ast.unparse(tree)


def run():
    assert inspect()["status"] == "verified"
    parts = read(ROOT / "selection.json")["parts"]
    original = TARGETS["fields"][1]
    # Search on prior public failures only. The other three components stay frozen.
    probes = [OBSERVATION, TARGETS["fields"][2], "unit(['a','4',''],0)==['4']"]
    store = {fingerprint(original): original}
    trace = {}
    for method in PRIMITIVES:
        src = replace_predicate(original, method)
        trace[method] = []
        for p in probes:
            trace[method].append(check(src, p))
            if not trace[method][-1]:
                break
    winners = [name for name, results in trace.items() if all(results)]
    assert len(winners) == 1

    def verify(state):
        src = store[state["fields"]]
        for p in probes:
            if not check(src, p):
                return Issue(("fields",), "failed", counterexample=p)
        return True

    def worker(t):
        src = replace_predicate(store[dict(t.context)["fields"]], winners[0])
        store[fingerprint(src)] = src
        return fingerprint(src)

    with TemporaryDirectory() as d:
        db = Journal(Path(d) / "db")
        swarm = Swarm(
            {"fields": fingerprint(original)},
            budget=3,
            contract="predicate-search",
            family="repair-suite",
            run_id="enumerate",
            journal=db,
            memory=Memory("python-v1", {"fields": Interface("unicode-v3")}),
        )
        result = swarm.solve(verify, worker)
        assert result
        parts["fields"] = store[result["fields"]]
    engine.freeze(
        HERE / "selection.json", {"trace": trace, "chosen": winners, "parts": parts}
    )
    passed = [
        k
        for k, src in parts.items()
        if check(src, TARGETS[k][2])
        and check(src, TESTS[k])
        and (k != "fields" or check(src, ALL))
    ]
    report = {
        "passed": passed,
        "probes": sum(map(len, trace.values())),
        "chosen": winners,
    }
    print(report)
    engine.freeze(HERE / "report.json", report)
    assert len(passed) == 4


if __name__ == "__main__":
    run()
