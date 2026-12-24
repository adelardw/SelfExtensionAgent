import asyncio
from types import SimpleNamespace as NS

import pytest

from src.harness.body_edit import Region
from src.harness.failure_feedback import Feedback, key, reversions, suite, symptom
from src.harness.recursive import Candidate, Job
from src.runtime import hitl


def summary(*names, total=4):
    return (
        "".join(f"FAILED tests/test_unit.py::{name} - details\n" for name in names)
        + f"{len(names)} failed, {total - len(names)} passed in 0.02s"
    )


def search():
    events = []
    return NS(
        path="f.py",
        contract_checks={},
        record=lambda kind, **data: events.append((kind, data)),
        events=events,
    )


def test_diagnostics_are_data_only():
    assert symptom("E    ACTUAL: np.float64(3.43)\nE    DESIRED: 2.50\n") == {
        "kind": "numeric",
        "actual": "3.43",
        "expected": "2.50",
    }
    assert symptom("E   assert -2 == 5")["unequal"] == ["-2", "5"]
    assert symptom("declaration has unsolved goals", True)["kind"] == "proof"
    assert key("at 0x1234 in 0.2s") == key("at 0x5555 in 3.03s")
    assert not suite(summary("a", "b").split("\n", 1)[1])
    assert not suite(summary("a", "a"))
    assert not suite(summary("a") + summary("b"))
    assert not suite("FAILED a.py::test_a\n1 failed, 1 skipped in 0.34s")


def test_partial_is_a_subset_not_a_count():
    s = search()
    f = Feedback(s)

    def candidate(label, log):
        s.contract_checks[label] = set(), {"test"}
        f.observe(label, label, "test", {"ok": False, "output": log})
        return Candidate(label, label, False, log)

    a = candidate("a", summary("one", "two"))
    b = candidate("b", summary("two"))
    assert f.compare(a, b) == "fewer_failures"
    assert f.compare(a, candidate("c", summary("stranger"))) == "regression"
    assert f.compare(a, candidate("d", summary("two", total=3))) == "unknown"
    assert f.assess(a, [b], "repair") and f.best == "b"
    assert not f.assess(b, [b, None], "pair")
    assert f.best == "b"
    fresh = f.prepare(b, Job("reason", {}, "low", ""), independent=True)
    assert fresh.context["possible_issues"]["observed_failure"]["preserve_partial"]
    assert "test_unit" not in repr(fresh.context) + repr(s.events)
    assert not Feedback(s).best


def test_reversions_bounded_and_validated():
    old = "    n = abs(x)\n    return (n + 4) / (n + 6)"
    new = "    n = x\n    return (n - 4) / (n - 6)"
    candidates = list(reversions(old, new))
    assert any("n - 4" in c and "n + 6" in c for c in candidates)
    assert any("n = abs(x)" in c and "n - 4" in c for c in candidates)
    assert not list(reversions(old, old))
    assert not list(reversions(old, "    x("))
    f = Feedback(search(), Region("f.py", "def f(x):\n", old, "    "))
    assert f.normalize("x", "def bad(") is None


def test_recovery_progress_and_independent_hint(tmp_path):
    from test_swarm_search import Lab, Script, run

    from src.runtime import hitl

    class Suite(Lab):
        async def preview_candidate(self, name, path, source):
            return {
                "ok": source == "pass",
                "output": summary(
                    *({"bad": ["one", "two"], "improved": ["two"]}.get(source, []))
                ),
            }

    model = Script(original="bad", proposals=["improved", "improved", "pass", "pass"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hitl, "_work_mode", {"": "auto"})
        _, r = run(
            tmp_path,
            model,
            lab=Suite,
            swarm_policy="recursive",
            swarm_recovery=True,
            swarm_failure_feedback=True,
        )
    events = r["swarm_search"]
    assert any(e.get("outcome") == "fewer_failures" for e in events)
    assert any(
        e["kind"] == "recovery-result" and e["progress"] and not e["passed"]
        for e in events
    )
    assert any(
        "observed_failure" in p.get("possible_issues", {}) for p in model.packets[1:]
    )
    assert any(e["kind"] == "recursive-group" and e["source"] != "main" for e in events)
    assert not any("test_unit" in str(e) for e in events if e["kind"] == "repair-delta")


@pytest.mark.parametrize(
    "enabled,missing", [(True, False), (False, False), (True, True)]
)
def test_local_counterfactual_and_final_recheck(
    tmp_path, monkeypatch, enabled, missing
):
    from test_swarm_search import CodingHarness, Script, Workspace

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "calc.py"
    suffix = " if x.is_integer() else 0" if missing else ""
    path.write_text(f"def adjust(x):\n    return (x + 4) / (x + 6){suffix}\n")

    class Lab(Workspace):
        live = 0

        async def preview_candidate(self, name, target, source, *, expected):
            assert "x + 4" in path.read_text()
            return {
                "ok": "x - 4" in source and "x + 6" in source,
                "output": "E   assert 9 == 2",
            }

        async def snapshot_check(self, name, network=False):
            self.live += 1
            return {
                "ok": "x - 4" in path.read_text() and "x + 6" in path.read_text(),
                "output": "E   assert 9 == 2",
            }

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            if "content" in schema.model_fields:
                return schema(
                    content="return (x - 4) / (x + 6)"
                    if missing
                    else "return (x - 4) / (x - 6)"
                )
            return schema.model_validate({"action": "finish", "summary": "ok"})

    cfg = {
        "model": "tiny",
        "backend": "openrouter",
        "action_protocol": "tools",
        "reproduce_first": True,
        "repair_body": True,
        "adaptive_tools": True,
        "checks": {"public": ["public"]},
        "required_checks": ["public"],
        "planning": "adaptive",
        "max_turns": 6,
        "swarm_policy": "recursive",
        "swarm_recovery": True,
        "swarm_search": "adaptive",
        "swarm_failure_feedback": enabled,
        "max_delegates": 1,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_nodes": 4,
            "allocation": {
                "enabled": True,
                "max_model_calls": 8,
                "integration_calls": 5,
            },
        },
    }
    engine = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        engine.run("Fix calc.py in function adjust. Check public then finish.")
    )
    assert (result["status"] == "done") == enabled, str(result["swarm_search"])[:1200]
    assert ("x - 4" in path.read_text()) == enabled
    assert engine.workspace.live == (2 if enabled else 1)
    assert any(
        e["kind"] == "repair-ablation" and e["passed"] for e in result["swarm_search"]
    ) == (enabled and not missing)
    assert any(e["kind"] == "repair-risk" for e in result["swarm_search"]) == missing
    assert (
        any("Independent verification" in msg for msg in result["warnings"]) == enabled
    )


def test_branch_risk_and_memory_on_uncontracted_revision():
    from src.coding.swarm_search import SwarmSearch, fingerprint
    from src.harness.failure_feedback import lost_predicates

    old = "    return max(edges) if graph.parallel() else weight"
    new = "    return weight"
    assert lost_predicates(old, new) == 1
    assert (
        lost_predicates(
            old, "    if not graph.parallel(): return weight\n    return max(edges)"
        )
        == 0
    )
    assert lost_predicates("    return max(xs)", "    return min(xs)") == 0
    assert lost_predicates("    if graph.parallel(): return 1", "    return (") is None
    ws = NS(changed={"f.py"}, file_digest=lambda path: fingerprint(new))
    owner = NS(ws=ws, harness=NS(config={}))
    first = SwarmSearch(owner, "adaptive")
    first.mark_disputed(fingerprint(new), path="f.py")
    second = SwarmSearch(owner, "adaptive")
    second.restore_disputes(list(first.disputes))
    assert not second.contract and second.unresolved()
    ws.changed = {"g.py"}
    assert not second.unresolved()
    ws.changed = {"f.py"}
    ws.file_digest = lambda path: fingerprint(old)
    assert not second.unresolved()
