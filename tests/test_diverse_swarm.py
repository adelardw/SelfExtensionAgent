import asyncio
from itertools import product
from types import SimpleNamespace as NS

import pytest
from test_evolution_runtime import policy
from test_swarm_search import Script, run

from src.harness.coevolution import Joint
from src.harness.diversity import Portfolio, alignment, contract, matrix, order
from src.harness.probes import probe
from src.harness.recursive import Candidate, Job
from src.runtime import hitl


def test_separate_methods_and_context(tmp_path):
    p = policy(tmp_path, "case")
    s = p.search
    s.o.harness.config["swarm_diversity"] = True
    s.joint = j = Joint(s)
    root = Candidate("main", "bad", False, "mismatch")
    job = Job(
        "repair",
        {
            "draft": "bad",
            "possible_issues": {"peer_evidence": {"peer_passes": [1], "preserve": []}},
        },
        "low",
        "",
    )
    alt = Job("reason", {"failure": "log"}, "low", "")
    first, second = j.prepare("main", root, [job, alt])
    issues = first.context["possible_issues"]
    assert issues["registered"]["checks"] == {"lint": "fail", "test": "fail"}
    assert issues["peer_evidence"]["by_check"] == {"test": "reuse"}
    assert not second.context and first.instruction != second.instruction
    assert "by_check" not in job.context["possible_issues"]["peer_evidence"]
    again = j.prepare("main", root, [job])[0]
    assert again.instruction != first.instruction
    j.reset("x", (1, 2))
    assert not j.diversity.used


def test_check_information():
    checks = ["a", "b", "c"]
    for flags in product((False, True), repeat=9):
        rows = {i: flags[3 * i : 3 * i + 3] for i in range(3)}
        rank = order(checks, rows)
        scores = {
            c: sum(rows[x][i] != rows[y][i] for x in rows for y in rows if x < y)
            for i, c in enumerate(checks)
        }
        assert sorted(rank) == checks and scores[rank[0]] == max(scores.values())
    rows = {
        "x": ({"a"}, {"b"}),
        "y": ({"a"}, {"a", "b", "c"}),
        "z": ({"a"}, {"b", "c"}),
        "w": ({"a"}, {"b", "c", "extra"}),
    }
    assert set(matrix(checks, rows)) == {"z"}
    assert not matrix(checks, rows, NS(incomplete={"z"}))
    assert not matrix(checks, rows, NS(ledger=NS(unstable={"b"})))
    assert not alignment(checks, {}, "z")
    assert alignment(["unsafe\nlabel"], {"z": (False,)}, "z") == {
        "count": 1,
        "failed_indices_first_8": [0],
    }


@pytest.mark.parametrize(
    "line",
    [
        "f(x) -> 4",
        "f(1) -> 4\nf(1) -> 3",
        "f(1) -> g()",
        "g(1) == 2",
        "f(1) -> 2 # optional",
        "f(1) -> 1e99",
        "f(2) -> '\\ud800'",
    ],
)
def test_conflicting_or_unsafe_examples(line):
    assert not contract("def f(x):\n" + line, True)


def test_examples_have_real_effect():
    task = "def f(n):\nf(2) -> 2\n>>> f(3) == 0"
    assert not contract(task, False)
    laws = contract(task, True)
    assert len(laws) == 2
    assert asyncio.run(probe("def f(n): return 0", laws)).failed == {laws[0].label}
    assert not asyncio.run(probe("def f(n): return 2 if n==2 else 0", laws)).failed
    public = "\n".join(f"assert f({i}) == 1" for i in range(6))
    assert contract(task + "\n" + public, True) == contract(public, False)


def test_owner_retry_avoids_repetition_and_stale_evidence():
    p = Portfolio()
    context = {
        "active_failure": {
            "output": "E  ACTUAL: 2\nE  DESIRED: 3",
            "status": "observed_failure",
        }
    }

    def choose(path):
        return p.owner(path, context, True, lambda *a, **kw: None)

    x, y = choose("a.py"), choose("a.py")
    assert x[0] != y[0] and x[1]["actual"] == "2"
    context["active_failure"]["status"] = "stale"
    assert choose("a.py")[1] == {}
    assert len({choose("x.lean")[0] for _ in range(3)}) == 3


@pytest.mark.parametrize("enabled", [False, True])
def test_loop(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    model = Script()
    _, out = run(
        tmp_path,
        model,
        swarm_policy="recursive",
        swarm_recovery=True,
        swarm_evolution=True,
        swarm_coevolution=True,
        swarm_exchange="auto",
        swarm_diversity=enabled,
    )
    assert out["status"] == "done"
    plans = [e for e in out["swarm_search"] if e["kind"] == "diverse-plan"]
    assert bool(plans) == enabled
    if enabled:
        assert any(p["representation"] == "table" for p in plans)
        assert any("registered" in v.get("possible_issues", {}) for v in model.packets)


def test_target_filter_does_not_hide_explicit_targets():
    from src.harness.swarm_evidence import focus_body

    text = (
        "FILE pkg/prefix.py (EOF)\ndef prefix():\n    return 0\n"
        "def two():\n    return 2\ndef suffix():\n    return 3"
    )

    def focus(goal):
        return focus_body(
            text, "Update pkg/prefix.py. " + goal, "pkg/prefix.py", resolve=True
        )

    assert "def suffix" in focus("Fix suffix using two small edits.")
    assert not focus("Fix suffix and two.")
    assert not focus("Fix suffix and prefix.")
    assert not focus("Fix suffix using `two` changes.")


@pytest.mark.parametrize("ban", ["", "without grind", "off", "previous"])
def test_failed_proof_uses_bounded_kernel_previews(ban):
    from src.harness.body_edit import Region
    from src.harness.failure_feedback import Feedback

    seen, disputed = [], []
    reg = Region(
        "P.lean", "theorem bounded (n : Nat) : n ≤ n := by\n", "  trivial", "  "
    )

    async def evaluate(label, proposal):
        seen.append(proposal)
        if len(seen) == 2:
            search.passing.append(proposal)

    search = NS(
        path=reg.path,
        expected=True,
        old=reg.prefix + reg.old,
        checks=["proof"],
        router=NS(recovery=NS(select=lambda *_: "local")),
        current=lambda: True,
        digest_seen=lambda _: False,
        record=lambda *a, **kw: None,
        passing=[],
        task="Repair proof " + ban,
        o=NS(harness=NS(config={"swarm_methods": ban != "off"})),
        joint=NS(diversity=ban != "previous", plans={}),
        evaluate=evaluate,
        materialize=str,
        mark_disputed=disputed.append,
    )
    evidence = Feedback(search, reg)
    evidence.observations["failed"] = True
    result = asyncio.run(evidence.isolate("main", "failed"))
    if ban:
        assert not result and not seen and not disputed
    else:
        assert seen == [reg.prefix + "  simp_all <;> omega", reg.prefix + "  simp_all"]
        assert result == seen[-1] and evidence.left == 1 and len(disputed) == 1


def test_multi_check_dispatch_rotates_without_dropping_checks(tmp_path):
    p = policy(tmp_path, "case")
    s = p.search
    s.o.harness.config["swarm_diversity"] = True
    j = Joint(s)
    s.router = p
    j.plans["a"] = (1,) * 7
    # Lint always fails. Test splits the observed candidates into two groups.
    s.contract_checks = {"x": ({"test"}, {"lint"}), "y": (set(), {"test", "lint"})}
    assert j.ordered_checks("a", s.checks) == ["test", "lint"]
    logs = []

    async def preview(name, path, text):
        logs.append(name)
        return {"ok": True, "truncated": name == "lint"}

    s.o.ws.preview_candidate = preview
    s.o.control.call = lambda fn: fn()
    assert asyncio.run(j.probe("a", "candidate"))
    assert not asyncio.run(j.probe("a", "candidate"))
    assert asyncio.run(j.probe("a", "candidate"))
    assert logs == ["test", "lint"] and s.checks == ["lint", "test"]


def test_rewrite_requires_matching_local_equation():
    from src.harness.failure_feedback import rewrite_name

    goal = "theorem fold_map {l : List Nat} : fold (map f l) = fold l := by\n"
    eq = "theorem fold_eq_sum {l} : fold l = sum l := by"
    unrelated = "theorem map_eq_iff : map f l = [] ↔ l = [] := by"
    assert rewrite_name(unrelated, goal) is None
    assert rewrite_name(eq + "\n" + unrelated, goal) == "fold_eq_sum"
    assert rewrite_name(eq.replace("_sum", "_sum]; exact bad"), goal) is None
    assert rewrite_name(eq.replace("fold", "folding"), goal) is None
