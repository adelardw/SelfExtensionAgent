"""Measure static test routing against observed Python calls on a fixed local panel.

Requires CPython >= 3.12. All test files are run. Only module names are recorded.
"""

import ast
import json
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

from src.coding.swarm_graph import _imports

from .coverage import ROOT

PANEL = [
    "chain",
    "collective",
    "collective_control",
    "collective_runtime",
    "continual_profile",
    "diverse_swarm",
    "edge_lattice",
    "joint_swarm",
    "paired_exchange",
    "recursive_swarm",
    "reference_peer",
    "return_repair",
    "semantic_router",
    "swarm_caller",
    "swarm_graph",
    "swarm_search",
    "thread_chat",
    "uncertainty_graph",
    "unified_runtime",
]
TESTS = [f"tests/test_{name}.py" for name in PANEL]
SEEDS = [
    "src/coding/thread_chat.py",
    "src/coding/swarm_runtime.py",
    "src/harness/coevolution.py",
    "src/coding/harness.py",
]


@cache
def module(filename):
    if "/src/" not in filename:
        return None
    p = Path(filename)
    if p.is_relative_to(ROOT / "src") and p.suffix == ".py":
        return p.relative_to(ROOT).as_posix()
    return None


class Trace:
    def __init__(self):
        self.observed = defaultdict(set)
        self.active = None

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        self.active = self.observed[item.path.relative_to(ROOT).as_posix()]
        try:
            yield
        finally:
            self.active = None

    def record(self, code, offset):
        if self.active is not None and code.co_name != "<module>":
            path = module(code.co_filename)
            if path:
                self.active.add(path)


def index():
    sources = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "src").rglob("*.py")
        if p.is_file() and not p.is_symlink() and p.name != "__init__.py"
    }
    refs = {}
    for path in sorted(sources.union(TESTS)):
        refs[path] = sources.intersection(
            _imports(path, ast.parse((ROOT / path).read_bytes()))
        )
    return refs


def compare(observed, refs):
    out = {}
    for seed in SEEDS:
        called = {t for t, s in observed.items() if seed in s}
        direct = {t for t in TESTS if seed in refs[t]}
        consumers = {p for p in refs if p.startswith("src/") and seed in refs[p]}
        one_hop = direct | {t for t in TESTS if refs[t] & consumers}
        co = {seed}
        while True:
            adjacent = {t for t in TESTS if refs[t] & co}
            extended = co.union(*(refs[t] for t in adjacent))
            if extended == co:
                break
            co = extended
        out[seed] = {"called_by": sorted(called)}
        for name, candidates in (
            ("direct", direct),
            ("one_consumer", one_hop),
            ("co_import", adjacent),
        ):
            out[seed][name] = {
                "selected": len(candidates),
                "observed": len(candidates & called),
                "missed": sorted(called - candidates),
            }
    return out


if __name__ == "__main__":
    refs = index()
    trace = Trace()
    monitor = sys.monitoring
    tool = monitor.COVERAGE_ID
    monitor.use_tool_id(tool, "architecture_review")
    try:
        monitor.register_callback(tool, monitor.events.PY_START, trace.record)
        monitor.set_events(tool, monitor.events.PY_START)
        status = pytest.main(["-q", "--tb=short", *TESTS], plugins=[trace])
    finally:
        monitor.set_events(tool, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.free_tool_id(tool)
    if status:
        raise SystemExit(status)
    assert set(trace.observed) == set(TESTS)
    print(json.dumps(compare(trace.observed, refs), indent=2, sort_keys=True))
