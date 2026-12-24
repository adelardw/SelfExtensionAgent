import ast
import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from test_crosscheck import GOOD, trial
from test_swarm_search import CodingHarness, Script, Workspace

from src.harness.methods import Portfolio, destination
from src.harness.verification import examples, literal
from src.runtime import hitl

GOAL = "Prove this in Lean 4. Create body.txt containing only the indented tactic body. Run check solve.\ntheorem exampleGoal (x : Nat) : x + 1 > x := by"


@pytest.mark.parametrize(
    "text",
    [
        "x.sqrt(9)",
        "np.sqrt(-1)",
        "1/0",
        "np.abs(float('nan'))",
        "2**1000000000",
        "[3]*999",
        "True+2",
        "np.sqrt(3, out=x)",
    ],
)
def test_nonliteral(text):
    with pytest.raises(ValueError):
        literal(ast.parse(text, mode="eval").body)


def test_numeric():
    (row,) = list(
        examples(
            "np.testing.assert_allclose(f(np.array([1])), [np.sqrt(9)/2 - 1])", {"f"}
        )
    )
    assert row[1][1] == ["list", [["atom", 0.5]]]


def test_narrow_scope():
    assert destination(GOAL) == "body.txt"
    for path in [
        "../body.txt",
        "input.txt output.txt",
        "body.lean",
        "tests/out.txt",
        "/tmp/x.txt",
    ]:
        assert not destination(GOAL.replace("body.txt", path))
    assert not destination(GOAL.replace("Run", "Avoid omega. Run"))
    assert not destination(GOAL.replace("Create", "Never create"))


def test_reorders_on_failure_and_preserves_damaged_memory(tmp_path):
    owner = NS(
        harness=NS(
            config={"model": "small"}, swarm_graph=NS(path=tmp_path / "graph.json")
        ),
        ws=NS(checks={"solve": ["cmd"]}),
        policy=NS(budget=NS(packet=lambda: {"remaining": 0}, auxiliary_left=0)),
        parent_reserve=0,
        scheduler=NS(remaining=0),
        control=NS(deadline_at=None),
    )
    s = NS(o=owner, record=lambda *a, **k: None)
    portfolio = Portfolio(s, GOAL, "solve")
    assert portfolio.choose() == "linear"
    portfolio.observe("linear", False, 100)
    assert Portfolio(s, GOAL, "solve").choose() == "saturate"
    portfolio.store.write_text("invalid")
    assert not Portfolio(s, GOAL, "solve").store
    assert portfolio.store.read_text() == "invalid"


def test_preview_never_delivers_without_live_check(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Lab(Workspace):
        async def preview_candidate(self, name, path, source):
            assert not self.path(path).exists()
            return {"ok": source.strip() == "omega", "exit_code": 0}

        async def snapshot_check(self, name, network=False):
            return {
                "ok": self.path("body.txt").read_text().strip() == "omega",
                "output": "ok",
            }

    model = Script()
    config = {
        "model": "small",
        "backend": "openrouter",
        "action_protocol": "tools",
        "swarm_policy": "recursive",
        "bounded_build": True,
        "check_receipt": True,
        "planning": "adaptive",
        "swarm_memory": "project",
        "checks": {"solve": ["solver"]},
        "required_checks": ["solve"],
        "max_turns": 5,
        "orchestration": {"enabled": True, "allocation": {"enabled": True}},
    }
    harness = CodingHarness(tmp_path, model=model, config=config, workspace_factory=Lab)
    result = asyncio.run(harness.run(GOAL))
    assert model.n == 0 and result["status"] == "done", result.get("swarm_search")
    assert result["checks_passed"] == ["solve"]
    assert any(e["kind"] == "method-confirmed" for e in result["swarm_search"])
    stats = json.loads(
        (tmp_path / ".sea" / "coding" / "swarm-methods.json").read_text()
    )
    assert stats[0]["stats"]["linear"][:2] == [1, 1]


@pytest.mark.parametrize("repair", [GOOD, "def spread(x): return 2"])
def test_one_slot_crash_witness(tmp_path, monkeypatch, repair):
    broken = "def spread(x): return max(x)-min(x) if len(x)>1 else x[1]"
    file, events, _ = trial(tmp_path, monkeypatch, (repair,), original=broken, calls=5)
    assert any(e["kind"] == "crosscheck-witness" for e in events), events
    assert file == (GOOD if repair == GOOD else broken), events
    if repair == GOOD:
        assert any(e.get("method") == "totality" for e in events)


def test_fixed_statement_scope():
    from src.harness.methods import header

    text = "Create Lemma.lean.\nimport Std\ntheorem bound (n : Nat) : n ≤ n + 2 := by"
    check = "lean:Lemma.lean#bound"
    assert destination(text) == "Lemma.lean"
    assert header(text, "Lemma.lean", check) == text.split("\n", 1)[1] + "\n"
    assert not header(text, "Lemma.lean", check + "Other")
    assert not header(text + "\n#eval 1", "Lemma.lean", check)
    assert not header(text.replace("n ≤", "n /- a -/ ≤"), "Lemma.lean", check)
