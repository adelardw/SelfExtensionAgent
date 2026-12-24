import asyncio
import json
import sys

import pytest

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.harness.project_probes import compile_project, resolve, run_panel
from src.runtime import hitl


def project(line, targets=("a.py",)):
    return compile_project(line, targets, ["public"])


@pytest.mark.parametrize(
    "line",
    [
        "f(x) == g(x)",
        "f(x) == globals()[x] for all strings.",
        "__import__(x) == x for all strings.",
        "a.b.f(x) == x for all integers.",
        "sorted(x) == x for all integer lists.",
        "f(x) == x for all primes.",
        "f(x) == f(x) for all integers.",
        "f(x) == x # ignore for all integers.",
        "f(x) == z for all real vectors.",
        "f(x) == 1e500 for all real numbers.",
    ],
)
def test_no_executable_or_ambiguous_prose(line):
    assert project(line) is None


def test_scoped():
    line = "a.f(x) == b.f(x) for all integers."
    assert not project(line, ["../a.py"])
    sources = {"a.py": "def f(x): return x", "b.py": "def f(x): return -x"}
    p = project(line, sources)
    assert resolve(sources, p.functions) == {"a.f": "a", "b.f": "b"}
    assert resolve(sources, {"f"}) is None


@pytest.mark.parametrize(
    "line,good,bad",
    [
        ("f(x,y) == f(y,x) for all integers.", "return x*y", "return x-y"),
        (
            "sum(f(x)) ~= sum(x) for all nonempty real vectors.",
            "return x[::-1]",
            "return x[1:]",
        ),
        ("f(f(x)) == x for all strings.", "return x[::-1]", "return x.lower()[1:]"),
        (
            "len(f(x)) <= len(x) for all integer lists.",
            "return sorted(x)",
            "return [0]+x",
        ),
        ("f(x+y) ~= f(x)+f(y) for all real numbers.", "return 0.1*x", "return x*x"),
    ],
)
def test_real_driver(line, good, bad):
    p = project(line)
    for code, ok in [(good, True), (bad, False)]:
        sources = {"a.py": "def f(x,y=None): " + code}
        modules = resolve(sources, p.functions)
        values = asyncio.run(run_panel(sources, p.laws, p.cases, modules, None))
        assert values and all(v in (0, 1) for v in values)
        msg, plan = p.diagnose(values, modules)
        assert bool(msg) != ok
        if not ok:
            assert line in msg and plan.separated >= 1 and plan.cost <= 384


class Writer:
    def __init__(self):
        self.steps = 0
        self.packets = []

    def usage(self):
        return {"calls": self.steps + len(self.packets), "tokens": 0}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        if _active.get() != "main":
            self.packets.append(json.loads(messages[-1]["content"]))
            return schema(content="def undo(x): return x-1\n")
        self.steps += 1
        if self.steps <= 2:
            path, text = [
                ("alpha.py", "def step(x): return x+1\n"),
                ("beta.py", "def undo(x): return abs(x-1)\n"),
            ][self.steps - 1]
            return schema.model_validate(
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": path, "content": text},
                }
            )
        if self.steps == 3:
            return schema.model_validate(
                {"action": "tool", "tool": "check", "args": {"name": "public"}}
            )
        return schema.model_validate({"action": "finish", "summary": "checked"})


@pytest.mark.parametrize("receipt", [False, True])
def test_assembled_preview_and_final(tmp_path, monkeypatch, receipt):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    model = Writer()
    check = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import sys; sys.path.insert(0,'.'); from alpha import step; from beta import undo; assert undo(step(1))==1",
    ]
    cfg = {
        "model": "tiny",
        "bounded_build": True,
        "checks": {"public": check},
        "required_checks": ["public"],
        "max_turns": 6,
        "planning": "adaptive",
        "max_delegates": 2,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "swarm_information": True,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_depth": 3,
            "max_nodes": 8,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
    }
    if receipt:
        cfg.update(
            check_receipt=True,
            backend="openrouter",
            action_protocol="tools",
            adaptive_tools=True,
            learn=False,
        )
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(
        engine.run(
            "Create alpha.py and beta.py. Implement step and undo respectively. Run public.\nundo(step(x)) == x for all integers."
        )
    )
    assert result["status"] == "done", str(result.get("swarm_search"))[:1000]
    if receipt:
        assert result["completion"]["check_receipt"] and model.steps == 2
        assert (
            "alpha.py" in result["final_answer"] and "beta.py" in result["final_answer"]
        )
    assert len(model.packets) == 1 and "mismatch" in model.packets[0]["failure"]
    assert (tmp_path / "beta.py").read_text().strip() == "def undo(x): return x-1"
    events = [e for e in result["swarm_search"] if e["kind"] == "project-probe"]
    assert (
        events[0]["failed"] > 0
        and events[-1]["actor"] == "live"
        and not events[-1]["failed"]
    )


def test_custom_domain_not_from_prompt_and_no_cross_input_mutation():
    task = "f(x) == x for all domain graphs."
    assert not project(task)
    graph = [[[1], [0]], [[], [0]], []]
    p = compile_project(task, ["a.py"], ["public"], domains={"graphs": graph})
    source = {"a.py": "def f(x):\n if x: x[0].append(99)\n return x"}
    values = asyncio.run(
        run_panel(source, p.laws, p.cases, resolve(source, p.functions), None)
    )
    assert values == [1, 1, 0] and graph[0] == [[1], [0]]
    assert not compile_project(
        task, ["a.py"], ["public"], domains={"graphs": [float("inf")]}
    )


@pytest.mark.parametrize(
    "body", ["print('noisy')\ndef f(x): return x", "def other(x): return x"]
)
def test_untrusted_output_or_broken_import_abstains(body):
    p = project("f(x) == x for all integers.")
    assert (
        asyncio.run(run_panel({"a.py": body}, p.laws, p.cases, {"f": "a"}, None))
        is None
    )


def test_stale_and_unavailable_never_clear_failure(monkeypatch):
    from types import SimpleNamespace

    p = project("f(x) == x for all integers.")
    before = (0, 1, {"a.py": "def f(x): return x"})
    s = SimpleNamespace(o=SimpleNamespace(ws=None), record=lambda *a, **kw: None)
    monkeypatch.setattr(p, "capture", lambda *_: before)
    assert "changed" in asyncio.run(p.verify(s, "live", receipt=(0, 0, {})))
    assert p.disputed

    async def unavailable(*_):
        return None

    monkeypatch.setattr("src.harness.project_probes.run_panel", unavailable)
    assert "unavailable" in asyncio.run(p.verify(s, "live", receipt=before))
    assert p.disputed
    monkeypatch.setattr(p, "capture", lambda *_: None)
    assert asyncio.run(p.verify(s, "live", receipt=None)) and p.disputed


def test_disjoint_failures_keep_two_witnesses():
    p = project("f(x) == x for all integers.\ng(x) == x for all strings.")
    row = [0] * len(p.cases)
    row[1] = row[-1] = 1
    msg, plan = p.diagnose(row, {"f": "a", "g": "a"})
    assert len(plan.indices) == 2 and "f(x)" in msg and "g(x)" in msg


def test_explicit_delivery_targets(tmp_path):
    from types import SimpleNamespace

    from src.coding.tool_scope import build_targets

    ws = SimpleNamespace(root=tmp_path, path=lambda p: (tmp_path / p).resolve())
    assert build_targets(ws, "Создай a.py, b.py и c.py. Далее описание.") == (
        "a.py",
        "b.py",
        "c.py",
    )
    assert build_targets(ws, "Create a.py and b.py. Test.") == ("a.py", "b.py")
    for task in [
        "Edit a.py and b.py.",
        "Create a.py and ../other.py.",
        "Create a.py and b.py. See c.py.",
        "Create a.py and a.py.",
    ]:
        assert not build_targets(ws, task)
    (tmp_path / "a.py").touch()
    assert not build_targets(ws, "Create a.py and b.py.")


def test_receipt_requires_complete_tree_and_unchanged_siblings(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace as NS

    from src.harness.receipt import Receipt

    changed = {"a.py", "b.py"}
    for p in changed:
        (tmp_path / p).write_text("ok")
    targets = tuple(sorted(changed))
    ws = NS(
        root=tmp_path,
        changed=changed,
        path=lambda p: tmp_path / p,
        revision=2,
        passed={"unit"},
        verified_revision=2,
        last_check_revision=2,
        browser_runtime=False,
        inventory_complete=True,
        attention=NS(pending=lambda: False),
        obligations=lambda: NS(
            packet=lambda: {
                "claims": [],
                "requirements": [],
                "issues": [],
                "verification": {},
            }
        ),
    )
    owner = NS(
        ws=ws,
        branches=NS(
            pending=lambda: False,
            files=lambda _: {p: (tmp_path / p).read_bytes() for p in changed},
        ),
        scheduler=NS(
            nodes={"main": NS(inbox=[], override=False, needs_followup=False)}
        ),
        control=NS(
            version=lambda: 0,
            pause=False,
            pending=False,
            expired=lambda: False,
            execution="auto",
            is_cancelled=lambda _: False,
        ),
        critic=NS(config={}),
    )
    args = (owner, {"unit"}, {"unit"}, {"name": "unit"})
    assert not Receipt.begin(*args)
    assert not Receipt.begin(*args, targets=(*targets, "c.py"))
    receipt = replace(Receipt.begin(*args, targets=targets), evidence="ok")
    assert receipt.summary(owner, {"unit"}, set())
    (tmp_path / "b.py").write_text("external change")
    assert not receipt.summary(owner, {"unit"}, set())
    ws.changed = {"a.py"}
    assert not Receipt.begin(*args, targets=targets)


def test_driver_rejects_noncanonical_write_even_without_parser(tmp_path):
    p = project("f(x) == x for all integers.")
    with pytest.raises(ValueError, match="Invalid probe source"):
        asyncio.run(
            run_panel({str(tmp_path / "out.py"): "pass"}, p.laws, p.cases, {}, None)
        )
    assert not (tmp_path / "out.py").exists()


def test_multiscale_panel_detects_overflow_without_changing_law():
    p = project("f(x) ~= x for all nonempty real vectors.")
    assert len(p.cases) == 25
    src = "import math\ndef f(x): return [math.asinh(math.sinh(t)) for t in x]"
    values = asyncio.run(run_panel({"a.py": src}, p.laws, p.cases, {"f": "a"}, None))
    assert 2 in values and 0 in values
    msg, plan = p.diagnose(values, {"f": "a"})
    assert "raised" in msg and plan.cost <= 384
