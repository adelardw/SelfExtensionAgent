from types import SimpleNamespace as NS

import pytest
from test_branch_archive import result
from test_hypothesis_game import game

from src.harness.collective_policy import (
    CollectivePolicy,
    Graph,
    Intervention,
    variants,
)
from src.harness.edge_lattice import EdgeLattice
from src.harness.hypothesis_game import allocate
from src.harness.recursive import Candidate, Recursive


def setup(mode="send"):
    a, s, x, batches = game()
    s.trace = []
    s.record = lambda event, **kwargs: s.trace.append(dict(kind=event, **kwargs))
    s.joint.collective = c = CollectivePolicy(s, mode)
    s.contract_checks["start"] = (set(), {"unit"})
    router = NS(table={}, key=lambda c: c)
    return a, s, x, batches, c, router


def test_restricted_graph_mutation_and_crossing():
    seed = Graph("repair", 3)
    elite = Graph("pair", 1)
    pool = variants(seed, [elite], {"repair", "pair"}, 3)
    assert Graph("pair", 3) in pool and Graph("repair", 1) in pool
    for ceiling in range(4):
        assert all(
            g.action == "repair" and not g.edges & ~ceiling
            for g in variants(Graph("repair", ceiling), [elite], {"repair"}, ceiling)
        )


def test_experiment_accounts_for_nondelivery(monkeypatch):
    log = []
    i = Intervention("audit", lambda event, **kwargs: log.append(kwargs))
    for draw, sent, value in [(0, True, 2), (7, False, -2)]:
        monkeypatch.setattr("secrets.randbelow", lambda n, d=draw: d)
        trial, send = i.assign("x")
        assert send == sent
        i.close(trial, False, True)
        assert log[-1]["itt"] == value
    assert not i.pending and i.effects["x"] == 0 and i.counts["x"] == 2
    with pytest.raises(ValueError):
        Intervention("invalid", None)


def test_owner_only_suppresses_optional_examples():
    *_, c, _ = setup("hold")
    source = {"untrusted_public_examples": [1], "mandatory": 1}
    packet = {"untrusted_context": source, "task": "job", "failure": "bad"}
    c.owner(packet)
    assert packet == {
        "untrusted_context": {"mandatory": 1},
        "task": "job",
        "failure": "bad",
    }
    assert "untrusted_public_examples" in source
    c.close()
    assert c.s.trace[-1]["itt"] is None and not c.s.trace[-1]["passed"]


@pytest.mark.parametrize("mode", ["send", "hold"])
def test_from_root_evidence_to_real_dispatch_and_credit(mode):
    a, s, x, _, c, router = setup(mode)
    r = Recursive(4, depth=2, width=2, exchange="auto", lattice=EdgeLattice())
    r.feedback = s.evidence
    r.remember(x)
    jobs = r.plan("main", x, 2)
    assert r.decision["selected"] == 2
    batches = {"repair": [jobs[0]]}
    values = {"repair": 0.5}
    plans = allocate(a, s, x, batches, values)
    proposals = c.plan(router, "logic", "main", x, batches, values, plans)
    jobs = c.dispatch(proposals["repair"], batches["repair"])
    field = "parent_evidence"
    assert (field in jobs[0].context.get("possible_issues", {})) == (mode == "send")
    s.record("delivery", actor="a")
    if mode == "send":
        s.record("exchange-input", actor="a", edge=field, source="main")
    s.evidence.screen("a", "better", "unit", result("a"))
    s.contract_checks["better"] = (set(), {"unit"})
    s.evidence.suites = {
        k: {"unit": v["unit"]} for k, v in s.evidence.ledger.rows.items()
    }
    row = Candidate("a", "better", False)
    c.finish([row], s.evidence, 1000)
    assert s.trace[-1]["gains"] == [0.5]
    assert c.elites and not c.context.pending
    assert c.bid("logic", "repair", plans["repair"].probes[0].kind) > 0.4


@pytest.mark.parametrize("why", ["private", "missing", "unstable", "regression"])
def test_only_measured_gains_promote(why):
    a, s, x, batches, c, router = setup()
    values = {"repair": 0.5, "pair": 0.5}
    plans = allocate(a, s, x, batches, values)
    choices = c.plan(router, "logic", "main", x, batches, values, plans)
    c.dispatch(choices["repair"], batches["repair"])
    actor = "private" if why == "private" else "child"
    if why != "missing":
        s.record("delivery", actor=actor)
    s.evidence.screen(
        actor, "new", "unit", result("d") if why == "regression" else result()
    )
    if why == "unstable":
        s.evidence.ledger.unstable.add("unit")
    c.finish([Candidate(actor, "new", why != "regression")], s.evidence, 100)
    assert not c.elites


def test_format_badness_penalizes_pairs_and_bid_changes_plan():
    a, s, x, batches, c, router = setup()
    s.continual = NS(
        profile=NS(
            rows=[{"kind": "worker-py", "choice": "body", "status": "invalid"}] * 12
        )
    )
    values = {"repair": 0.5, "pair": 0.5}
    c.plan(router, "logic", "main", x, batches, values, {})
    assert values["pair"] < values["repair"] < 0.5
    original = a.propose(s, x, batches)["repair"]
    changed = a.propose(
        s, x, batches, bid=lambda role, k: 10 if k != original.probes[0].kind else 0
    )["repair"]
    assert original.probes[0].kind != changed.probes[0].kind


def test_collective_representation_recovery_is_scoped():
    from src.harness.body_edit import Region
    from src.harness.continual import Controller

    def adapter(**config):
        host = NS(config=dict(swarm_continual="session", **config), model=NS(name="m"))
        return Controller(NS(o=NS(harness=host), record=lambda *a, **k: None))

    py = Region("f.py", "def f():\n", "    return 0", "    ")
    lean = Region("f.lean", "theorem f : True := by\n", "  trivial", "  ")
    for c in (
        adapter(),
        adapter(swarm_collective="adaptive", swarm_line_patches=False),
    ):
        c.last = (py, "body", "invalid")
        assert c.select(py, "lines", 1)[0] == "lines"
    c = adapter(swarm_collective="adaptive")
    assert c.select(py, "body", 0)[0] == "body"
    c.last = (lean, "body", "invalid")
    assert c.select(lean, "lines", 1)[0] == "lines"
    c.last = (py, "body", "invalid")
    c.note("py", "body", "invalid")
    assert c.select(py, "lines", 1) == ("patch", "invalid")
    c.last = None
    c.note("py", "patch", "valid")
    assert c.select(py, "body", 0)[0] != "patch"
    c.note("py", "patch", "valid")
    assert c.select(py, "body", 0)[0] == "patch"
    c.last = (py, "patch", "invalid")
    assert c.select(py, "lines", 1)[0] != "patch"


@pytest.mark.parametrize("fail", [False, True])
def test_numbered_recovery_goes_through_ordinary_edit_validation(fail):
    import asyncio

    from src.harness.body_edit import Region, propose

    region = Region("f.py", "def f():\n", "    return 0", "    ")

    async def model(messages, schema, effort):
        assert "numbered_body" in messages[1]["content"]
        return schema(
            edits=[
                {"start": 1, "end": 1, "lines": ["return" if not fail else "return ("]}
            ]
        )

    async def invoke():
        return await propose(
            model,
            region,
            "fix",
            {},
            NS(model_validate=lambda x: x),
            "low",
            "",
            representation="patch",
        )

    if fail:
        with pytest.raises(ValueError):
            asyncio.run(invoke())
    else:
        assert asyncio.run(invoke())["args"]["new"] == "    return"


def test_combined_links_lose_only_one_optional_card_and_respect_private_branch():
    _, s, root, _, c, router = setup("hold")
    r = Recursive(6, depth=3, width=2, exchange="auto", lattice=EdgeLattice())
    r.feedback = s.evidence
    r.remember(root)
    for actor, residual in (("x", "a"), ("y", "b")):
        r.parents[actor] = "main"
        r.roles[actor] = "repair"
        r.level[actor] = 1
        s.contract_checks[actor] = (set(), {"unit"})
        s.evidence.screen(actor, actor, "unit", result(residual))
        r.remember(Candidate(actor, actor, False, "wrong result"))
    anchor = r.history[1]
    jobs = r.plan("x", anchor, 1)
    assert r.decision["selected"] == 3
    batch = {"repair": jobs}
    options = c.plan(router, "logic", "x", anchor, batch, {"repair": 1.0}, {})
    [job] = c.dispatch(options["repair"], batch["repair"])
    hints = job.context["possible_issues"]
    assert "peer_evidence" not in hints and hints["parent_evidence"]["actor"] == "x"
    assert c.context.pending[1] == ("peer_evidence", False, 0)
    c.close()
    r.shareable = lambda actor: actor != "y"
    r.plan("x", anchor, 1)
    assert r.decision["offered"] == 2


def test_repeated_assignments_adapt_by_channel(monkeypatch):
    monkeypatch.setattr("secrets.randbelow", lambda n: 7)
    policy = Intervention("adaptive", lambda *a, **k: None)
    for _ in range(4):
        t, send = policy.assign("peer")
        assert not send
        policy.close(t, False, True)
    t, _ = policy.assign("peer")
    assert policy.pending[t][-1] == 0.25
    t, _ = policy.assign("parent")
    assert policy.pending[t][-1] == 0.75
