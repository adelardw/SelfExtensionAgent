import pytest

from src.harness.actions import ActionSwarm, Library, Rule, rewrite
from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue

FACT = "digit"
MATCH = "X.isdigit()"
PATCH = "X.isascii() and X.isdigit()"
RULE = Rule.parse(FACT, MATCH, PATCH)
OLD = "def f(a): return a.isdigit()"
NEW = rewrite(RULE, OLD)


def check(src, p):
    return src == NEW or p == "ok"


def setup(tmp_path):
    db = Journal(tmp_path / "db")
    lib = Library(db, "p", "v")
    assert lib.admit(
        RULE, "old", OLD, witness="err", challenge="err2", regression="ok", check=check
    )
    return lib


@pytest.mark.parametrize(
    "expr",
    [
        "X.__class__",
        "foo(X)",
        "(lambda x:x)(X)",
        "X ** 9",
        "X ** 2 ** 2",
        "0",
        "Y.isascii()",
        "X.isdigit()",
        "X.isascii() => X.isdigit()",
        None,
    ],
)
def test_bad_proposal(expr):
    with pytest.raises(ValueError):
        Rule.parse(FACT, MATCH, expr)


def test_rewrite():
    assert "a.isascii() and a.isdigit()" in NEW
    assert "a[i].isascii()" in rewrite(RULE, "def f(a,i):return a[i].isdigit()")
    assert rewrite(RULE, "def f(a):return a().isdigit()") is None
    assert rewrite(RULE, "def f(a):return a is None") is None
    assert rewrite(Rule(FACT, MATCH, "foo(X)"), OLD) is None


def test_admission(tmp_path):
    lib = Library(Journal(tmp_path / "db"), "s", "v")
    for result in (None, True, False, 1):
        assert not lib.admit(
            RULE,
            "old",
            OLD,
            witness="err",
            challenge="err2",
            regression="ok",
            check=lambda s, p, r=result: r,
        )
    with pytest.raises(ValueError):
        lib.admit(
            RULE,
            "old",
            OLD,
            witness="err",
            challenge="err",
            regression="ok",
            check=check,
        )
    seen = []

    def propose(fact, pattern, witness, i):
        seen.append(witness)
        return ["???", PATCH, PATCH][i]

    logs = lib.discover(
        "old",
        FACT,
        MATCH,
        OLD,
        propose=propose,
        witness="err",
        challenge="err2",
        regression="ok",
        check=check,
        attempts=3,
    )
    assert seen == ["err"] * 3
    assert [l[0] for l in logs] == ["invalid", "admitted", "duplicate"]
    assert lib.snapshot("old") == ()
    assert lib.snapshot("new") == (RULE,)
    assert all(
        not Library(lib.journal, *params).snapshot("new")
        for params in [("s", "v", 2), ("t", "v"), ("s", "v2")]
    )


def make(lib, *, recipient=True, tag=FACT, run="job", budget=3, other=False):
    data = {fingerprint(OLD): OLD}

    def store(s):
        data[fingerprint(s)] = s
        return fingerprint(s)

    initial = {"f": fingerprint(OLD)}
    specs = {"f": Interface("1", facts=(tag,))}
    if other:
        initial["g"] = "empty"
        specs["g"] = Interface("2")
    return ActionSwarm(
        initial,
        budget=budget,
        library=lib,
        contract="new",
        family="t",
        journal=lib.journal,
        run_id=run,
        memory=Memory("v", specs),
        recipients={("f", "f")} if recipient else set(),
        store=store,
        resolve=data.get,
    )


def verify(row):
    return (
        True
        if row["f"] == fingerprint(NEW)
        else Issue(("f",), "repair", counterexample="bad")
    )


def test_reuse_replay_and_budget(tmp_path):
    lib = setup(tmp_path)
    s = make(lib)
    assert s.solve(verify, None) == {"f": fingerprint(NEW)}
    assert s.used == 3
    assert make(lib).solve(None, None) == s.state
    assert not make(lib, run="short", budget=2).solve(verify, None)


def test_isolation(tmp_path):
    lib = setup(tmp_path)
    for i, kwargs in enumerate([{"recipient": False}, {"tag": "unrelated"}]):
        seen = []
        assert not make(lib, run=str(i), **kwargs).solve(verify, seen.append)
        assert len(seen) == 1
    s = make(lib, run="joint", budget=4, other=True)
    s.solve(
        lambda r: Issue(("f", "g"), "joint", counterexample="conflict"), lambda t: None
    )
    assert not any(e[0] == "action" for e in s.events)


def test_revocation(tmp_path):
    lib = setup(tmp_path)
    s = make(lib)
    assert not lib.audit(RULE, OLD, "p", lambda s, p: None)
    results = iter([True, False, True, None])
    assert not lib.audit(RULE, OLD, "p", lambda s, p: next(results))
    assert lib.audit(RULE, OLD, "p", lambda s, p: s == OLD)
    assert not s.solve(verify, None)
    reopened = Library(Journal(tmp_path / "db"), "p", "v")
    assert not reopened.admit(
        RULE, "other", OLD, witness="x", challenge="y", regression="ok", check=check
    )
    assert not reopened.snapshot("new")
    with pytest.raises(ValueError, match="contract mismatch"):
        make(reopened)


def test_no_ambiguous_choice(tmp_path):
    lib = setup(tmp_path)
    assert lib.admit(
        Rule.parse(FACT, MATCH, "'0' <= X <= '9'"),
        "old",
        OLD,
        witness="x",
        challenge="y",
        regression="ok",
        check=lambda s, p: s != OLD or p == "ok",
    )
    s = make(lib)
    assert s.solve(verify, lambda t: fingerprint(NEW))
    assert not any(e[0] == "action" for e in s.events)


def test_recover_aliases():
    from src.harness.action_recovery import normalize_reply

    p = "math.floor(X/Y)"

    def normalize(s, reply):
        return normalize_reply("division", p, "def f(a,b):return " + s, reply)

    assert normalize("math.floor(b/a)", "b//a") == "X // Y"
    assert normalize("math.floor(a/b)", "Y//X") == "Y // X"
    for src in (
        "math.floor(a/a)",
        "math.floor(a/b)+math.floor(b/a)",
        "math.floor((a+1)/b)",
    ):
        assert not normalize(src, "a//b")
    for reply in ("a//X", "a//c", "a()//b", "a//math", "X.__class__"):
        assert not normalize("math.floor(a/b)", reply)


def test_fair_independent_checks(tmp_path):
    from src.harness.action_recovery import independent_verifier

    lib = setup(tmp_path)
    s = make(lib, budget=5, other=True)
    order = []

    def check_part(k, ref, probe):
        order.append(k)
        return False

    s.solve(
        independent_verifier(s, {"f": "f", "g": "g"}, check_part, lambda s: True),
        lambda t: None,
    )
    assert order[:2] == ["f", "g"]
    assert s.state["f"] == fingerprint(NEW) and not s.finished
    s = make(lib, run="another")
    integrated = []
    assert not s.solve(
        independent_verifier(
            s, {"f": "p"}, lambda *a: True, lambda state: integrated.append(state)
        ),
        None,
    )
    assert integrated
