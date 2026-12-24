import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from test_swarm_graph import Lab, Script, check, run, write

from src.coding.budget import budget_for
from src.coding.control import SessionControl
from src.coding.swarm_search import LineDraft
from src.harness.discovery import Discovery, Domain
from src.harness.rebuild import Repairs, interface, sha, transplant
from src.runtime import hitl

BAD = "def cost(x): return 42\n"
GOOD = "def cost(x):\n    return x*x\n"


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


class Model(Script):
    def __init__(self, answers):
        super().__init__([write("cost", BAD), check("unit"), check("unit")])
        self.answers = iter(answers)
        self.rewrites = []

    async def __call__(self, messages, schema, effort):
        if schema is not LineDraft:
            return await super().__call__(messages, schema, effort)
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        self.rewrites.append(json.loads(messages[-1]["content"]))
        return schema(lines=next(self.answers).splitlines())


@pytest.mark.parametrize("public_green", [False, True])
def test_two_rounds(tmp_path, monkeypatch, public_green):
    model = Model(["def cost(x): return x+9", GOOD])
    seen = []

    async def public(self, name, network=False):
        text = (self.root / "cost.py").read_text()
        seen.append(text)
        return {"ok": public_green or text == GOOD, "output": "check"}

    monkeypatch.setattr(Lab, "snapshot_check", public)
    monkeypatch.setattr(
        Lab,
        "experiment_domains",
        {"unit": Domain("cost.py", "cost", ((3,),), lambda x: x * x)},
        raising=False,
    )
    engine, result = run(
        tmp_path,
        model,
        ["unit"],
        "Create cost.py with cost(x) returning its square.",
        swarm_policy="recursive",
        swarm_rebuild=True,
    )
    assert len(model.rewrites) == 2, [
        e for e in result["swarm_search"] if "rebuild" in e["kind"]
    ]
    assert len(model.rewrites[-1]["untrusted_tests"]) == 2
    assert [
        r["outcome"] for r in result["swarm_search"] if r["kind"] == "rebuild-screen"
    ] == ["refuted", "consistent"]
    assert (
        seen == [BAD, GOOD]
        and engine.workspace.revision == 2
        and engine.workspace.passed == {"unit"}
    )


def test_only_own_exact_files():
    r = Repairs()
    r.observe_edit("edit", {"path": "cost.py", "old": "a", "new": "b"})
    assert not r.created
    r.observe_edit("write", {"path": "cost.py", "content": BAD})
    r.observe_edit("edit", {"changes": [{"path": "cost.py", "old": "42", "new": "x"}]})
    assert r.created["cost.py"] == "def cost(x): return x\n"
    r.observe_edit("edit", {"path": "cost.py", "old": "x", "new": "x*x"})
    assert not r.created


@pytest.mark.parametrize(
    "case",
    ["steered", "budget", "stale", "turns", "limit", "pause", "unowned", "revision"],
)
def test_guard(case):
    ctl = SessionControl()
    ctl.execution = "auto"
    r = Repairs(created={"cost.py": BAD}, failed={"unit": (1, sha(BAD))})
    ws = NS(
        changed={"cost.py"},
        revision=1,
        last_check_revision=1,
        file_digest=lambda _: sha(BAD),
    )
    s = NS(
        o=NS(control=ctl, ws=ws),
        experiments=NS(domains={"unit": NS(path="cost.py", function="cost")}),
        rep_left=8,
    )

    def request():
        return r.request(s, {"unit"}, {"cost.py": sha(BAD)}, "goal", steps)

    steps = 5
    assert request()
    if case == "steered":
        ctl.pending.append("change")
    elif case == "budget":
        s.rep_left = 1
    elif case == "stale":
        ws.file_digest = lambda _: sha(GOOD)
    elif case == "turns":
        steps = 2
    elif case == "limit":
        r.attempts["unit"] = 2
    elif case == "pause":
        ctl.pause = True
    elif case == "unowned":
        r.created.clear()
    elif case == "revision":
        ws.revision = 2
    assert request() is None


def test_replay_outside_panel_and_no_history_leak():
    ctl = SessionControl()
    ctl.execution = "auto"
    seen = []

    async def observe(d, source, inputs):
        seen.append(inputs)
        return [x if x != 100 else 0 for (x,) in inputs]

    d = Domain("cost.py", "cost", ((100,),), lambda x: x, observe)
    plan = Discovery({"unit": d})
    plan.repairs = Repairs()
    s = NS(o=NS(control=ctl), rep_left=10, record=lambda *a, **kw: None)

    def probe(actor, include=False):
        return asyncio.run(plan.probe(s, "unit", BAD, actor, include_seeds=include))

    assert probe("live", True)
    assert not probe("private")
    assert probe("live")
    assert len(plan.repairs.witnesses["unit"]) == 1
    assert "100" in plan.repairs.witnesses["unit"][0][2]


def test_interface():
    assert interface(GOOD, "cost")[:2] == interface(BAD, "cost")[:2]
    assert interface(GOOD, "cost")[:2] != interface("def cost(y): return 1", "cost")[:2]
    assert not interface(GOOD + BAD, "cost")
    assert not interface("def cost(:", "cost")


def test_recover_execution_failure_without_inventing_a_witness(tmp_path, monkeypatch):
    model = Model([GOOD])
    seen = []

    async def public(self, name, network=False):
        text = (self.root / "cost.py").read_text()
        seen.append(text)
        return {
            "ok": text == GOOD,
            "exit_code": 0 if text == GOOD else 1,
            "output": "TypeError: private-stderr",
        }

    async def observe(d, source, inputs):
        if source == BAD:
            raise ValueError("Isolated execution failed")
        return [x * x for (x,) in inputs]

    monkeypatch.setattr(Lab, "snapshot_check", public)
    monkeypatch.setattr(
        Lab,
        "experiment_domains",
        {"unit": Domain("cost.py", "cost", ((3,),), lambda x: x * x, observe)},
        raising=False,
    )
    engine, result = run(
        tmp_path,
        model,
        ["unit"],
        "Create cost.py with cost(x) returning its square.",
        swarm_policy="recursive",
        swarm_rebuild=True,
    )
    assert seen == [BAD, GOOD] and engine.workspace.passed == {"unit"}
    assert len(model.rewrites) == 1
    packet = model.rewrites[0]
    assert not packet["untrusted_tests"] and packet["failure_class"] == "TypeError"
    assert "private-stderr" not in str(packet)
    assert packet["public_examples"] == [{"args": [3], "expected": 9}]
    assert not any(e["kind"] == "experiment-confirmed" for e in result["swarm_search"])


def test_preserve_other_definitions_and_annotations():
    prefix = "CONSTANT=9\ndef other(): return 1\n"
    tail = "assert other() == 1\n"
    text = prefix + "def cost(x: int) -> int: return 0\n" + tail
    merged = transplant(
        text, "import math\ndef cost(x): return math.floor(x*x)\n", "cost"
    )
    assert merged.startswith(prefix + "def cost(x: int) -> int:\n    import math")
    assert merged.endswith(tail)
    assert not interface("@decorator\n" + BAD, "cost")
    assert interface("import math\n" + GOOD, "cost")
    assert transplant("def cost(x: int): return 1", GOOD, "cost").startswith(
        "def cost(x: int)"
    )


@pytest.mark.parametrize(
    "bad",
    [
        "def cost(y): return 42",
        "other()\n" + GOOD,
        "def other(): return 1\n" + GOOD,
        "async def cost(x): return x",
    ],
)
def test_reject_incompatible_drafts(bad):
    with pytest.raises(ValueError):
        transplant(BAD, bad, "cost")


def test_retry_text_transport_with_lines(tmp_path, monkeypatch):
    from src.coding.model import draft_text_transport
    from src.coding.swarm_search import Draft

    formats = []

    class Cloud(Model):
        async def __call__(self, messages, schema, effort):
            from src.coding.supervisor import _active

            if _active.get() != "main":
                return await super().__call__(messages, schema, effort)
            if schema in (Draft, LineDraft):
                formats.append((schema, draft_text_transport.get()))
            if schema is Draft:
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return Draft(content="")
            return await super().__call__(messages, schema, effort)

    async def public(self, name, network=False):
        return {"ok": (self.root / "cost.py").read_text() == GOOD, "output": "check"}

    monkeypatch.setattr(Lab, "snapshot_check", public)
    monkeypatch.setattr(
        Lab,
        "experiment_domains",
        {"unit": Domain("cost.py", "cost", ((3,),), lambda x: x * x)},
        raising=False,
    )
    engine, result = run(
        tmp_path,
        Cloud([GOOD]),
        ["unit"],
        "Create cost.py with cost(x) returning its square.",
        swarm_policy="recursive",
        swarm_rebuild=True,
        backend="openrouter",
    )
    assert formats == [(Draft, True), (LineDraft, False)]
    assert engine.workspace.passed == {"unit"}
    assert not draft_text_transport.get()
    assert any(e.get("reason") == "schema" for e in result["swarm_search"])


def test_local_unique_relational_repair(tmp_path, monkeypatch):
    broken = "def allowed(lo,hi,n):\n    if lo + hi <= n:\n        return True\n    return False\n"

    class Local(Model):
        def __init__(self):
            super().__init__([])
            self.actions = iter([write("policy", broken), check("unit")])

    seen = []

    async def public(self, name, network=False):
        seen.append((self.root / "policy.py").read_text())
        return {"ok": True, "output": "check"}

    monkeypatch.setattr(Lab, "snapshot_check", public)
    seeds = ((2, 5, 3), (1, 3, 7), (0, 5, 3))
    monkeypatch.setattr(
        Lab,
        "experiment_domains",
        {"unit": Domain("policy.py", "allowed", seeds, lambda lo, hi, n: hi - lo <= n)},
        raising=False,
    )
    model = Local()
    engine, result = run(
        tmp_path,
        model,
        ["unit"],
        "Create policy.py testing whether hi minus lo is at most n.",
        bounded_build=True,
        swarm_policy="recursive",
        swarm_rebuild=True,
    )
    assert not model.rewrites
    assert seen == [broken, broken.replace("lo + hi", "hi - lo")]
    assert engine.workspace.passed == {"unit"}
    assert any(
        e.get("outcome") == "unique" and e.get("tested") == 11
        for e in result["swarm_search"]
    )


def test_local_ambiguous_never_applied():
    from src.coding.harness import Turn
    from src.harness.rebuild import Proposal

    text = "def ok(a,b,t):\n    if a+b<t: return 1\n    return 0\n"
    mem = Repairs(reasons={"unit": "independent mismatch"})

    async def probe(*args, **kwargs):
        return ""

    search = NS(
        experiments=NS(
            domains={"unit": NS(observe=None, function="ok")}, repairs=mem, probe=probe
        ),
        rep_left=28,
        record=lambda *a, **kw: None,
    )
    proposal = Proposal("unit", "ok.py", text, interface(text, "ok"), 1, "goal")
    assert asyncio.run(proposal.local(search, Turn)) is None
    assert "unit" in mem.local_tried
