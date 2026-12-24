import asyncio
from types import SimpleNamespace as NS

import pytest
from test_swarm_graph import Lab, Script, check, run, write

from src.harness.chain import RecoveryChain
from src.harness.collective_policy import Intervention
from src.harness.independent import laws
from src.harness.peer_sequence import sequential
from src.harness.recursive import Candidate, Job
from src.harness.representation_runtime import run_one
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


@pytest.mark.parametrize(
    "task,public,bad,good",
    [
        (
            "For all integers x, y, cost(x,y) = x*x - y.",
            "assert cost(1,0) == 1",
            "def cost(x,y): return x-y",
            "def cost(x,y): return x*x-y",
        ),
        (
            "cost is permutation invariant.",
            "assert cost([2,4]) == 2",
            "def cost(x): return x[0]",
            "def cost(x): return min(x)",
        ),
        (
            "cost must not mutate its inputs.",
            "assert cost([3,1]) == 1",
            "def cost(x): x.sort(); return x[0]",
            "def cost(x): return min(x)",
        ),
    ],
)
def test_unseen_counterexample(task, public, bad, good):
    (code,) = laws("cost.py", task, [public])
    assert asyncio.run(run_one("cost.py", bad, code)) is False
    assert asyncio.run(run_one("cost.py", good, code)) is True


@pytest.mark.parametrize(
    "contract",
    [
        "For all integers x, cost(x) = __import__('os')",
        "For all integers x, cost(x) = x // x",
        "For all integers x, cost(x) = x + 1",
        "Maybe cost is permutation invariant.",
        "cost is permutation invariant unless empty.",
        "For all integers x, cost(x) = x ** 100000000",
    ],
)
def test_abstain(contract):
    assert not laws("cost.py", contract, ["assert cost(1) == 1"])


def test_diamond_and_blocking():
    ws = NS(revision=1, passed=set("abcde"), verified_revision=1)
    deps = {"a": "", "b": "a", "c": "a", "d": "bc", "e": ""}
    active = dict.fromkeys("e")
    graph = NS(
        plan={k: {"needs": list(v)} for k, v in deps.items()},
        observed={},
        ws=ws,
        damaged=False,
        valid=lambda: active,
        _active=lambda _: active,
        begin=lambda args, *_: set(deps[args["name"]]) <= active.keys(),
    )
    attempts = set(deps)
    c = RecoveryChain(graph, NS(attempted=attempts, record=lambda *a, **k: None))
    c.invalidate(["a"], failed=True)
    assert ws.passed == attempts == {"e"}
    assert c.next_check({}, "", 0) is None
    ws.revision += 1
    for name in "abcd":
        assert c.next_check({}, "", 0) == name
        c.schedule(name)
        assert c.next_check({}, "", 0) != name
        graph.observed[name] = (2, name)
        active[name] = {}
        ws.passed.add(name)
        c.observe(name, {"ok": True})
    assert not c.pending
    c.invalidate(["d"])
    ws.revision += 1
    active.clear()
    assert c.next_check({}, "", 0) == "a"
    graph.damaged = True
    assert not c.next_check({}, "", 0)


def test_recheck_after_owner_repair(tmp_path, monkeypatch):
    async def preview(ws, name, path, source, *, expected=None):
        return {"ok": True, "output": "preview"}

    monkeypatch.setattr(Lab, "preview_candidate", preview)
    original = Lab.snapshot_check
    calls = []

    async def verify(ws, name, network=False):
        calls.append(name)
        if calls == ["a", "b", "a"]:
            return {"ok": False, "exit_code": 1, "output": "regression"}
        return await original(ws, name, network)

    monkeypatch.setattr(Lab, "snapshot_check", verify)
    model = Script(
        [
            write("a", "def a(): return 1"),
            check("a"),
            write("b", "from a import a\ndef b(): return 1"),
            check("b"),
            check("a"),
            ("read", {"path": "a.py"}),
            ("edit", {"path": "a.py", "old": "return 1", "new": "return 1 # repaired"}),
        ],
        ["def a(): return 1"] * 8,
    )
    engine, r = run(
        tmp_path,
        model,
        ["a", "b"],
        "Create a.py and b.py and check both",
        swarm_policy="recursive",
        swarm_continual="session",
        swarm_collective="send",
        swarm_steps={
            "a": {"outputs": ["a.py"]},
            "b": {"outputs": ["b.py"], "inputs": ["a.py"]},
        },
        max_turns=15,
        bounded_build=True,
    )
    assert calls == list("abaab"), (
        calls,
        r.get("error"),
        r["status"],
        r["swarm_search"][-5:],
    )
    assert r["status"] == "done"
    assert engine.workspace.passed == set("ab")
    assert [x["check"] for x in r["swarm_search"] if x["kind"] == "chain-restored"] == [
        "a",
        "b",
    ]


@pytest.mark.parametrize(
    "mode,mask,stale,expected",
    [
        ("send", 3, False, True),
        ("hold", 3, False, False),
        ("send", 2, False, False),
        ("send", 3, True, False),
    ],
)
def test_peer(mode, mask, stale, expected):
    trace = []

    def record(kind, **k):
        trace.append(dict(kind=kind, **k))

    base = NS(failed={"1", "2"}, compatible=lambda x: True)
    ledger = NS(
        baseline={"k": base},
        unstable={"k"} if stale else set(),
        rows={"private": {"k": NS(failed={"1"})}},
    )
    control = NS(pending=False, version=lambda: 0)
    channel = Intervention(mode, record)
    search = NS(
        o=NS(harness=NS(config={}), control=control),
        checks=["k"],
        trace=trace,
        current=lambda: True,
        record=record,
        joint=NS(collective=NS(context=channel)),
    )
    feedback = NS(
        ledger=ledger,
        allowed=lambda _: True,
        seeded={"k"},
        search=search,
        incomplete=set(),
    )
    controller = NS(
        lattice=NS(ceiling=mask), feedback=feedback, shareable=lambda _: True
    )
    calls = []

    async def generate(job):
        calls.append(job)
        if len(calls) == 1:
            return Candidate("one", "private", False)
        if expected:
            assert "private" not in repr(job.context)
            assert job.context["possible_issues"]["peer_evidence"]["remaining"] == 1
            record("exchange-input", actor="two", edge="peer_evidence", source="one")
        else:
            assert not job.context
        return Candidate("two", "ok", True)

    jobs = [Job("repair", {}, "low", ""), Job("reason", {}, "low", "")]
    asyncio.run(sequential(controller, search, jobs, generate))
    assert len(calls) == 2 and not channel.pending
    assert any(e.get("delivered") for e in trace) == expected


def test_real_sibling_packet(tmp_path, monkeypatch):
    # Fix only the topology so the test exercises the real delivery/ledger path.
    from src.harness import recovery_cost

    choose = recovery_cost.choose

    def paired(record, room, funds, values, costs, *, stage):
        if "pair" in costs and room.workers >= 2:
            return "pair"
        return choose(record, room, funds, values, costs, stage=stage)

    monkeypatch.setattr(recovery_cost, "choose", paired)

    async def preview(ws, name, path, source, *, expected=None):
        rows = {
            "0": "return 1" in source,
            "1": "return 1" in source or "return 2" in source,
        }
        ok = all(rows.values())
        return {
            "ok": ok,
            "case_outcomes": rows,
            "exit_code": int(not ok),
            "output": "pass" if ok else "mismatch",
        }

    monkeypatch.setattr(Lab, "preview_candidate", preview)
    model = Script(
        [
            write("a", "def a():\n    if 1 < 0: return 3\n    return 0"),
            check("a"),
            write("b", "def b(): return 1"),
            check("b"),
            check("a"),
        ],
        ["def a(): return 2", "def a(): return 1"] + ["def a(): return 1"] * 8,
    )
    engine, r = run(
        tmp_path,
        model,
        ["a", "b"],
        "Create a.py and b.py and check both",
        swarm_policy="recursive",
        swarm_continual="session",
        swarm_collective="send",
        swarm_steps={
            "a": {"outputs": ["a.py"]},
            "b": {"outputs": ["b.py"], "inputs": ["a.py"]},
        },
        swarm_case_witness=True,
        public_case_examples={"a": {"0": "assert a() == 1"}},
        orchestration={
            "enabled": True,
            "local_slots": 1,
            "cloud_slots": 1,
            "max_nodes": 12,
            "max_depth": 3,
            "max_branches": 2,
            "decision": {"max_calls": 0},
            "allocation": {
                "enabled": True,
                "max_model_calls": 25,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
        max_turns=15,
        bounded_build=True,
    )
    t = r["swarm_search"]
    assert any(e.get("edge") == "peer_evidence" for e in t), [
        e
        for e in t
        if e["kind"]
        in {
            "peer-window",
            "graph-dispatch",
            "recursive-group",
            "branch-progress",
            "delivery",
        }
    ]
    assert model.branches[1]["possible_issues"]["peer_evidence"]["fix"] == "a() == 1"
    assert engine.workspace.passed == {"a", "b"}


def test_only_valid_declared_snapshot(tmp_path):
    import hashlib

    from src.harness.representation_runtime import challenge, plan

    async def invoke(op):
        return await op()

    control = NS(pending=False, version=lambda: 0, deadline_at=None, call=invoke)
    helper = tmp_path / "helper.py"
    data = b"def inc(x): return x+1\n"
    helper.write_bytes(data)
    ws = NS(root=tmp_path, path=lambda key: tmp_path / key)
    graph = NS(
        damaged=False,
        ws=ws,
        valid=lambda: {
            "helper": {"files": {"helper.py": hashlib.sha256(data).hexdigest()}}
        },
        _active=lambda x: x,
        plan={
            "helper": {"outputs": ["helper.py"], "needs": []},
            "next": {"outputs": ["succ.py"], "needs": ["helper"]},
        },
    )
    s = NS(
        o=NS(ws=ws, harness=NS(config={}), control=control),
        hierarchy=NS(graph=graph),
        verification=True,
        rep_left=4,
        record=lambda *a, **kw: None,
    )
    s.representations = plan(s, "For all integers x, succ(x) = x + 1.")

    def probe(source):
        return asyncio.run(challenge(s, "next", "succ.py", source, "live"))

    code = "from helper import inc\ndef succ(x): return inc(x)"
    assert probe(code) is True
    assert probe(code + " + 1") is False
    assert probe(code.replace("helper", "another")) is None
    helper.write_bytes(data + b"# changed")
    assert probe(code) is None
    assert s.rep_left == 2


def test_unrelated_change_cannot_unlock_failed_root():
    ws = NS(passed=set(), revision=3)
    files = {"a.py": "before"}
    g = NS(
        plan={"a": {"needs": []}},
        ws=ws,
        damaged=False,
        observed={},
        valid=dict,
        _active=lambda _: {},
        begin=lambda *_: (0, {"name": "a", "files": dict(files)}, ws.revision),
    )
    c = RecoveryChain(g, NS(attempted=set(), record=lambda *a, **kw: None))
    c.observe("a", {"ok": False}, g.begin())
    ws.revision += 1
    assert c.next_check({}, "", 0) is None
    files["a.py"] = "after"
    assert c.next_check({}, "", 0) == "a"


@pytest.mark.parametrize(
    "permitted,passed", [(True, True), (True, False), (False, False)]
)
def test_rescue_cannot_promote_an_unchecked_answer(monkeypatch, permitted, passed):
    from src.harness import case_witness
    from src.harness.chain import rescue

    async def wave(requests, profiles):
        assert len(requests) == 1 and "secret draft" not in repr(requests)
        return [{"result": NS(content="new draft")}]

    async def evaluate(row):
        if passed:
            s.passing.append(row["result"].content)

    monkeypatch.setattr(
        case_witness,
        "observed",
        lambda *_: [{"example": "assert k(2)==4", "passed": False}],
    )
    s = NS(
        o=NS(
            harness=NS(config={}),
            control=NS(version=lambda: 0, pending=False),
            scheduler=NS(harnesses=NS(enabled=False)),
        ),
        joint=NS(collective=NS(control=True)),
        expected=None,
        passing=[],
        current=lambda: True,
        evidence=NS(archive=True),
        capacity=lambda: int(permitted),
        stage_preview=True,
        hierarchy=NS(graph=NS(plan={"out": {"needs": ["k"]}})),
        checks=["k"],
        wave=wave,
        evaluate_child=evaluate,
        record=lambda *a, **kw: None,
    )
    assert asyncio.run(rescue(s, "secret draft")) == ("new draft" if passed else None)


@pytest.mark.parametrize(
    "attempts,failed,expected", [(1, "ab", False), (2, "ab", True), (2, "b", False)]
)
def test_reserve_only_after_stagnation(monkeypatch, attempts, failed, expected):
    from src.harness import case_witness, chain
    from src.harness.repair_ledger import Sample

    monkeypatch.setattr(chain, "rescue_scope", lambda s: 1)
    monkeypatch.setattr(case_witness, "observed", lambda *_: [{"passed": False}])
    cases = frozenset("abc")
    ledger = NS(
        baseline={"k": Sample(3, frozenset("ab"), 0, cases)},
        unstable=set(),
        rows={"draft": {"k": Sample(3, frozenset(failed), 0, cases)}},
    )
    s = NS(
        marginal=NS(dispatched=attempts),
        checks=["k"],
        evidence=NS(ledger=ledger, seeded={"k"}, incomplete=set()),
    )
    assert chain.reserve(s, "original") == expected
    ledger.unstable.add("k")
    assert not chain.reserve(s, "original")
