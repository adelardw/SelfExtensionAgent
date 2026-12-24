import asyncio
from types import SimpleNamespace

import pytest

from src.coding.harness import Workspace
from src.coding.obligations import digest
from src.coding.swarm_components import components, replacements
from src.coding.swarm_compose import combine_python
from src.coding.swarm_graph import SwarmGraph


def graph(root, names="abc"):
    folder = root / ".sea" / "coding" / "one"
    folder.mkdir(exist_ok=True, parents=True)
    ws = Workspace(root, folder, {k: ["python", f"test_{k}.py"] for k in names})
    return SwarmGraph(ws, {}, set(names))


def proposal(name, source, rank=0):
    value = {name + ".py": source}
    return rank, digest(value), value


def test_cycle_is_one_repair_not_two_rechecks():
    assert components({"x": {"y"}, "z": {"y"}, "y": {"x"}}) == [("x", "y"), ("z",)]
    base = "def x(n): return y(n-1) if n else 0\ndef y(n): return x(n-1) if n else 1\ndef z(): return 1\n"
    alt = "def x(n): return y(n-1) if n else 1\ndef y(n): return x(n-1) if n else 0\ndef z(): return 0\n"
    events = []
    s = SimpleNamespace(
        failed=[("a", base, "x"), ("b", alt, "z")],
        progress={"a": (1,), "b": (0,)},
        checks=["z", "x"],
        passing=[],
        digest_seen=lambda _: False,
        record=lambda kind, **data: events.append(data),
    )

    async def evaluate(actor, code):
        assert code == alt[:-2] + "1\n"
        s.passing.append(actor)

    s.evaluate = evaluate
    asyncio.run(combine_python(s, limit=1))
    assert events[0]["component_size"] == 2 and s.passing


def test_incompatible_swaps_and_lookups():
    base = "import math as m\ndef a(x): return x\ndef b(): return a(1)"
    for peer in [
        base.replace("a(x)", "a(x,y)"),
        base.replace("math", "random").replace("return x", "return m.random()"),
    ]:
        assert replacements(("a", base), [("b", peer)]) == []
    assert (
        replacements(("a", base), [("b", base.replace("return x", "return globals()"))])
        is None
    )


def test_locality_and_binding(tmp_path):
    g = graph(tmp_path)
    pool = {
        "a": [
            proposal("alpha", "def f(x): return x"),
            proposal("alpha", "def f(*, n): return n"),
        ],
        "b": [proposal("beta", "from alpha import f as z\ndef run(): return z(n=1)")],
        "c": [proposal("gamma", "value=0"), proposal("gamma", "value=1")],
    }
    calls = []

    async def check(name, files):
        calls.append((name, set(files)))
        if name is None:
            return files["gamma.py"] == "value=1"
        files.clear()
        return True

    stats = {}
    accepted, ids = asyncio.run(g.compose(pool, check, report=stats, limit=6))
    assert stats["incompatible"] == 2 and stats["plans"] == 2
    assert stats["spent"] == 6 and stats["finals"] == 2
    assert [s for n, s in calls if n == "b"] == [{"alpha.py", "beta.py"}]
    assert [s for n, s in calls if n == "c"] == [{"gamma.py"}] * 2
    assert calls[-1] == (None, set(accepted))
    assert ids["a"] == pool["a"][1][1] and not g.ws.passed and not g.nodes
    assert not (tmp_path / "alpha.py").exists()


def test_projection_is_version_dependent(tmp_path):
    g = graph(tmp_path, "ab")
    pool = {
        "a": [proposal("a", "def f(): return 0"), proposal("a", "def f(): return 1")],
        "b": [proposal("b", "import a as h\nv=h.f()"), proposal("b", "v=0")],
    }
    seen = []

    async def check(name, files):
        if name == "b":
            seen.append(set(files))
            return set(files) == {"b.py"} or files["a.py"].endswith("1")
        return name is not None or len(files["b.py"]) > 5

    stats = {}
    result = asyncio.run(g.compose(pool, check, report=stats, costs={"a": 3}))
    assert result[0]["a.py"].endswith("1")
    assert seen == [{"a.py", "b.py"}, {"b.py"}, {"a.py", "b.py"}]
    assert stats["pruned"] == 1 and stats["scopes"]["b"] == ["a", "b"]


def test_reserve_and_cycle(tmp_path):
    g = graph(tmp_path, "ab")
    pool = {"a": [proposal("a", "import b")], "b": [proposal("b", "import a")]}
    calls = []

    async def check(name, files):
        assert set(files) == {"a.py", "b.py"}
        calls.append(name)
        return True

    for limit in (5, 6):
        stats = {}
        result = asyncio.run(
            g.compose(pool, check, limit=limit, costs={"a": 2, None: 3}, report=stats)
        )
        if limit == 5:
            assert not calls and not result and stats["stop"] == "budget"
        else:
            assert calls == ["b", "a", None] and stats["components"] == [("a", "b")]


def test_no_cross_epoch_cache_or_ambiguous_success(tmp_path):
    g = graph(tmp_path, "a")
    pool = {"a": [proposal("a", "x=1")] * 3}
    seen = []

    async def check(name, files):
        seen.append(name)
        return True if len(seen) != 3 else 1

    assert asyncio.run(g.compose(pool, check))
    assert asyncio.run(g.compose(pool, check)) is None
    assert seen == ["a", None, "a"]

    async def stale(name, files):
        g.ws.checks["a"].append("new")
        return True

    assert asyncio.run(g.compose(pool, stale)) is None


@pytest.mark.parametrize("source", ["from a import *", "from . import a", "eval('1')"])
def test_bad_proposals(tmp_path, source):
    g = graph(tmp_path, "a")
    for item in (
        proposal("a", source),
        proposal("../a", "v=1"),
        (0, "bad", {"a.py": "x"}),
    ):
        with pytest.raises(ValueError):
            asyncio.run(g.compose({"a": [item]}, None))
    with pytest.raises(ValueError):
        asyncio.run(g.compose({"a": [proposal("a", "x=1")]}, None, costs={"a": 0}))


def test_preview_only_for_unique_test_evidence(tmp_path):
    g = graph(tmp_path, "ab")
    task = "Create left.py and right.py"
    (tmp_path / "test_a.py").write_text("from left import f")
    (tmp_path / "test_b.py").write_text("import right as k")
    assert g.preview_target("left.py", task) == "a"
    assert g.preview_target("right.py", task) == "b"
    (tmp_path / "test_b.py").write_text("import left, right")
    assert g.preview_target("left.py", task) is None
    assert not g.plan and not g.ws.passed


def test_lower_bound_covers_abi_and_exact_dependency_failures(tmp_path):
    g = graph(tmp_path)
    pool = {
        "a": [
            proposal("a", "def f(x): return x"),
            proposal("a", "def f(x,y): return x"),
        ],
        "b": [proposal("b", "from a import f\nz=f(1)")],
        "c": [proposal("c", "v=1"), proposal("c", "v=2")],
    }

    async def verify(label, files):
        return label != "b"

    report = {}
    assert (
        asyncio.run(
            g.compose(
                pool, verify, report=report, refresh_costs={"a": 3, "b": 2, "c": 1}
            )
        )
        is None
    )
    r = report["repair"]
    assert report["stop"] == "exhausted" and r["cost"] == 2
    assert r["refresh"] == ["b"] and set(r["keep"]) == {"a", "c"}
    assert r["conflicts"] == 2
    assert asyncio.run(g.compose(pool, verify, report=report, limit=1)) is None
    assert report["stop"] == "budget" and "repair" not in report


def test_cut_bound_against_explicit_subsets():
    import itertools
    import random

    from src.coding.swarm_reuse import repair_bound

    rng = random.Random(9217)
    for n in range(1, 7):
        options = {k: [SimpleNamespace(key=b) for b in (0, 1)] for k in range(n)}
        rows = list(itertools.product((0, 1), repeat=n))
        for _ in range(10):
            prices = {k: rng.randint(1, 7) for k in options}
            clauses = set()
            for row in rows:
                indices = sorted(rng.sample(list(options), rng.randint(1, n)))
                clauses.add(tuple((k, row[k]) for k in indices))
            actual = repair_bound(options, clauses, prices)
            assert all(not set(c) <= set(actual["keep"].items()) for c in clauses)
            for mask in rows:
                if sum(prices[k] * mask[k] for k in options) >= actual["cost"]:
                    continue
                for row in rows:
                    assert any(
                        all(not mask[k] and row[k] == v for k, v in c) for c in clauses
                    )


def test_mixed_prefix_guides_a_live_child_without_adding_a_slot():
    from src.coding.swarm_search import SwarmSearch

    rows = []
    draft = "def low(): return 1\ndef top(): return low()"

    async def wave(jobs, actor):
        rows.append((jobs[0][2], actor))
        return []

    search = SimpleNamespace(
        o=SimpleNamespace(
            scheduler=SimpleNamespace(nodes={"main": None, "worker": None})
        ),
        capacity=lambda _: 1,
        failed=[("worker", "bad", "low"), ("mix-0", draft, "top")],
        progress={"worker": (0,), "mix-0": (1,)},
        checks=["low", "top"],
        path="a.py",
        expected=None,
        record=lambda *_a, **_k: None,
        wave=wave,
    )
    asyncio.run(SwarmSearch.repair_failures(search))
    data, actor = rows[0]
    assert actor == "worker" and data["draft"] == draft
    assert data["repair_hint"] == {"suspect": ["top"], "direct_inputs": ["low"]}


def test_refine_charges_and_rechecks_after_refresh(tmp_path):
    g = graph(tmp_path, "ab")
    pool = {"a": [proposal("a", "v=0")], "b": [proposal("b", "v=1")]}
    seen = []

    async def verify(label, files):
        seen.append(label)
        return label != "a" or files["a.py"] == "v=1"

    async def propose(keys, keep):
        assert keys == ("a",) and keep == {"b": pool["b"][0][1]}
        seen.append("new")
        keep.clear()
        return {"a": proposal("a", "v=1")}

    report = {}
    for limit in [5, 6]:
        seen.clear()
        result = asyncio.run(
            g.refine(
                pool,
                verify,
                propose,
                limit=limit,
                report=report,
                refresh_costs={"a": 2},
            )
        )
        if limit == 5:
            assert not result and seen == ["a"] and report["stop"] == "refresh_budget"
        else:
            assert result[0] == {"a.py": "v=1", "b.py": "v=1"}
            assert seen == ["a", "new", "a", "b", None] and report["spent"] == 6
            assert len(report["epochs"]) == 2 and not g.ws.passed
    assert pool["a"][0][2] == {"a.py": "v=0"}


def test_refine_stops_on_duplicate_or_changed_output(tmp_path):
    g = graph(tmp_path, "a")
    pool = {"a": [proposal("a", "v=1")]}

    async def reject(_label, _files):
        return False

    async def duplicate(_keys, _keep):
        return {"a": pool["a"][0]}

    async def moved(_keys, _keep):
        return {"a": proposal("b", "v=1")}

    report = {}
    assert (
        asyncio.run(g.refine(pool, reject, duplicate, rounds=8, report=report)) is None
    )
    assert report["stop"] == "duplicate" and report["spent"] == 2
    with pytest.raises(ValueError):
        asyncio.run(g.refine(pool, reject, moved))


def test_unavailable_verifier_is_charged_but_proves_nothing(tmp_path):
    g = graph(tmp_path, "a")

    async def timeout(*_args):
        raise TimeoutError

    stats = {}
    with pytest.raises(TimeoutError):
        asyncio.run(
            g.refine({"a": [proposal("a", "v=1")]}, timeout, None, report=stats)
        )
    assert stats["spent"] == 1 and stats["stop"] == "unavailable"
    assert "repair" not in stats["epochs"][0]
