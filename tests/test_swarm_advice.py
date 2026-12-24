from dataclasses import replace

import pytest

from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue, Swarm
from src.harness.transfer import (
    Lesson,
    Transfer,
    TransferSwarm,
    derive,
    learn_repair,
    risks,
)

BAD = "def unit(a,b): return int(a / b)"
GOOD = "def unit(a,b): return a // b"
DATA = {fingerprint(s): s for s in (BAD, GOOD)}
SPEC = Memory("public", {"u": Interface("u", facts=("exact-int",))})
POLICY = Transfer(
    "workspace",
    frozenset({("reader", "u")}),
    (Lesson("workspace", "old", "float", "private"),),
)


def test_risks():
    assert risks(BAD) == {"float"} and not risks(GOOD)
    assert risks("def f(x): return sum(x)+max(x)") == {"reread"}
    assert not risks("def f(x): return [v for v in x]")
    assert not risks("def ??")


def test_gate_fail_closed():
    def try_pair(check):
        return derive(
            "a",
            "b",
            ("exact-int",),
            BAD,
            GOOD,
            witness="old",
            challenge="new",
            regression="small",
            check=check,
        )

    for result in (True, False, None, 1):
        assert try_pair(lambda s, p, value=result: value) is None
    assert not try_pair(lambda s, p: s == GOOD or p != "old")
    assert not try_pair(
        lambda s, p: s == GOOD and p != "small" or s == BAD and p == "small"
    )
    with pytest.raises(ValueError):
        derive(
            "a",
            "b",
            (),
            BAD,
            GOOD,
            witness="p",
            challenge="p",
            regression="r",
            check=None,
        )


def test_transfer_edges():
    choose = POLICY.select
    args = ("reader", "u", "new", ("exact-int",))
    assert choose(*args)
    assert not choose("reader", "v", "new", args[-1])
    assert not choose("writer", *args[1:])
    assert not choose("reader", "u", "old", args[-1])
    assert not choose(*args[:3], ("float",))
    assert not replace(POLICY, scope="other").select(*args)
    assert not replace(POLICY, reactive=True).select(*args, {"reread"})


def build(tmp_path, policy=POLICY, spec=SPEC, **kw):
    return TransferSwarm(
        {"u": "empty"},
        budget=5,
        owners={"u": "reader"},
        journal=Journal(tmp_path / "db"),
        family="f",
        contract="new",
        run_id="run",
        memory=spec,
        transfer=policy,
        resolve=DATA.get,
        **kw,
    )


def verify(row):
    if row["u"] == fingerprint(GOOD):
        return True
    return Issue(
        ("u",),
        "repair" if row["u"] != "empty" else "implement",
        counterexample="fail" if row["u"] != "empty" else "",
    )


def test_real_repair_and_replay(tmp_path):
    s = build(tmp_path, replace(POLICY, reactive=True))
    hints = []

    def propose(turn):
        hints.append(getattr(turn.memory, "rule", ""))
        return fingerprint(GOOD if len(hints) > 1 else BAD)

    assert s.solve(verify, propose)
    assert hints[0] == "" and hints[1] and "private" not in hints[1]
    assert s.used == 5
    replay = build(tmp_path, replace(POLICY, reactive=True))
    assert replay.solve(None, None) == s.state
    with pytest.raises(ValueError, match="contract mismatch"):
        build(tmp_path)
    for run in (s, replay):
        rule = learn_repair(
            run,
            "u",
            scope="workspace",
            contract="new",
            resolve=DATA.get,
            challenge="challenge",
            regression="ok",
            check=lambda source, probe: source == GOOD or probe == "ok",
        )
        assert rule.pattern == "float"
        assert not learn_repair(
            run,
            "u",
            scope="workspace",
            contract="new",
            resolve=lambda key: GOOD,
            challenge="challenge",
            regression="ok",
            check=None,
        )


@pytest.mark.parametrize("reason", ["size", "grants", "scope"])
def test_no_overflow_or_unauthorized_delivery(tmp_path, reason):
    s = build(
        tmp_path,
        replace(POLICY, scope="other") if reason == "scope" else POLICY,
        replace(SPEC, max_bytes=128) if reason == "size" else SPEC,
        grants={} if reason == "grants" else None,
    )
    observed = []
    s.solve(verify, lambda t: observed.append(t) or fingerprint(GOOD))
    assert len(observed) == int(reason != "grants")
    assert all(not getattr(t.memory, "rule", None) for t in observed)


def test_no_false_veto(tmp_path):
    s = build(tmp_path)
    # A formula using / can still be correct on its own contract.
    assert s.solve(
        lambda r: True if r["u"] == fingerprint(BAD) else Issue(("u",), "generate"),
        lambda _: fingerprint(BAD),
    )
    assert any(e[0] == "advice" for e in s.events)
    assert isinstance(s, Swarm)


def test_bounded_action_requires_evidence_and_permission():
    from types import SimpleNamespace

    from src.harness.iterator_repair import buffered_candidate
    from src.harness.transfer import CATALOG, Advice

    src = "def f(values): return sum(values)+max(values)"
    hint = Advice(rule=CATALOG["reread"][1], avoid=("probe",))
    turn = SimpleNamespace(memory=hint, target="u", context=(("u", fingerprint(src)),))
    for cap in (0, -1, None, True, 65537):
        assert buffered_candidate(turn, src, max_items=cap) is None
    patch = buffered_candidate(turn, src, max_items=8)
    assert "_swarm_islice(values, 9)" in patch and "values[8:]" in patch
    assert buffered_candidate(turn, patch, max_items=8) is None
    for bad in ("def f(a): yield a", "def f(): pass", "def ???", "@d\ndef f(x):pass"):
        invalid = SimpleNamespace(
            memory=hint, target="u", context=(("u", fingerprint(bad)),)
        )
        assert buffered_candidate(invalid, bad, max_items=8) is None
    for denied in (replace(hint, avoid=()), replace(hint, rule="other")):
        assert (
            buffered_candidate(SimpleNamespace(memory=denied), src, max_items=8) is None
        )
