import asyncio
import sys
from types import SimpleNamespace

from src.coding.swarm_search import SwarmSearch
from src.harness.obligations import add_guards
from src.harness.probes import compile_laws, probe

TASK = """Create answer.py. Require positive step and nonnegative n or i, raising ValueError on violations.
def chunks(n, step) returns the number of chunks.
def starts(n, step) returns the number of chunks plus one. Call chunks.
def index(i, step) returns the containing chunk.
assert chunks(4, 2) == 2"""
BAD = """def chunks(n,step):
    return -(-n//step)
def starts(n,step):
    return -(-n//step)+1
def index(i, step):
    return i//step"""
FIXED = BAD.replace("-(-n//step)+1", "chunks(n,step)+1")


def test_bounds_transfer():
    laws = compile_laws(TASK)
    assert [l.kind for l in laws] == ["example", "bounds", "bounds", "calls", "bounds"]
    r = asyncio.run(probe(BAD, laws))
    assert len(r.failed) == 4
    improved = add_guards(BAD, laws, r.failed)
    r = asyncio.run(probe(improved, laws))
    assert r.failed == {laws[3].label}
    assert "must call chunks" in r.witnesses[0]
    assert add_guards(improved, laws, r.failed) is None
    r = asyncio.run(probe(add_guards(FIXED, laws, [l.label for l in laws]), laws))
    assert not r.failed
    assert not add_guards(BAD, laws, [])


def test_no_guess():
    assert not compile_laws(
        "Do not require positive a, raising ValueError on violations.\ndef f(a)"
    )
    assert not compile_laws(
        "Require positive a or b, raising ValueError on violations.\ndef f(a,b)"
    )
    assert not compile_laws(
        "Require positive a, raising ValueError on violations.\ndef f(a,b)"
    )
    assert not compile_laws(
        "Require positive a, raising ValueError on violations.\ndef f(a)\ndef f(a)"
    )
    assert not compile_laws(
        "Require positive a, raising ValueError on violations.\ndef f(a=1)"
    )
    assert not compile_laws(
        "Require positive a, raising ValueError on violations unless skipped.\ndef f(a)"
    )
    s = SwarmSearch(SimpleNamespace(harness=SimpleNamespace(config={})), "adaptive")
    s.bind_contract(TASK + "\nCreate peer.py", {"unit"})
    assert s.contract is None


def app(tmp_path, monkeypatch, source, proposals, *, steps=6):
    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    cfg = {
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy; assert runpy.run_path('answer.py')['chunks'](4,2)==2",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": steps,
        "planning": "adaptive",
        "bounded_build": True,
        "swarm_policy": "recursive",
        "swarm_search": "adaptive",
        "orchestration": {
            "enabled": True,
            "max_nodes": 3 if steps > 3 else 2,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 4,
            },
        },
    }
    model = Model(original=source, proposals=proposals)
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(engine.run(TASK))
    return model, engine, result


def test_local_only(tmp_path, monkeypatch):
    model, engine, r = app(tmp_path, monkeypatch, FIXED, ())
    assert r["status"] == "done" and not model.packets
    assert any(e.get("strategy") == "bounds" for e in r["swarm_search"])
    assert "raise ValueError" in (tmp_path / "answer.py").read_text()
    assert any(e["kind"] == "contract-final" and e["ok"] for e in r["swarm_search"])
    # A passing preview must not be used to approve subsequent edits.
    (tmp_path / "answer.py").write_text(BAD)
    assert not asyncio.run(engine.workspace.execute("check", {"name": "unit"}))["ok"]
    assert not engine.workspace.passed


def test_only_caller_repaired(tmp_path, monkeypatch):
    model, _, r = app(
        tmp_path, monkeypatch, BAD, ("def starts(n,step):return chunks(n,step)+1",)
    )
    assert r["status"] == "done"
    assert [m["target_function"] for m in model.packets] == ["starts"]
    assert "must call chunks" in model.packets[0]["possible_issues"]["diagnostic"]


def test_weaker_test_cannot_clear_failure(tmp_path, monkeypatch):
    _, _, r = app(tmp_path, monkeypatch, BAD, ("def starts(n,step):return 5",), steps=3)
    assert r["status"] != "done" and not r["checks_passed"]
    assert any(e["kind"] == "contract-final" and not e["ok"] for e in r["swarm_search"])


def test_forward_search_only_uses_declared_symbols():
    from src.harness.contracts import forward_proof

    header = (
        "theorem thing (n : Nat) (hx : Given n) (hy : More n) : Out n ∧ Done n := by"
    )
    text = "theorem build (n : Nat) (a : Given n) : Out n\ninductive Key : Prop\n  | pair (x : Given n) (y : More n) : Key\ntheorem unknown; eval evil"
    body = forward_proof(header, text)
    assert "build n hx" in body and "Key.pair hx hy" in body and "eval" not in body
    assert not forward_proof(header, "theorem invalid; unknown")
    assert not forward_proof("theorem id (n : Nat) : n=n := by", text)


def test_paired_search_reuses_draft():
    from src.harness.obligations import paired_transform

    laws = compile_laws(
        "norm(X, Z) is batch invariant.\nclassify(X, y, Z) is batch invariant."
    )
    wrong = """def norm(a,b):
    center=b.mean(axis=0)
    return a-center,center
def classify(x,y,z):
    p,_=norm(x,x)
    q,_=norm(z,z)
    return y[((p[:,None,:]-q)**2).sum(-1).argmin(0)]"""
    assert not paired_transform(wrong, laws, ())
    assert not paired_transform(
        wrong.replace("a-center", "a-foo(center)"), laws, [laws[0].label]
    )
    wrong = wrong.replace("b.mean(axis=0)", "np.mean(b,axis=0)")
    wrong = "import numpy as np\n" + wrong
    choices = paired_transform(wrong, laws, [laws[0].label])
    assert len(choices) == 2
    assert "norm(x, z)" in choices[0]
    assert not asyncio.run(probe(choices[0], laws)).failed
    assert asyncio.run(probe(choices[1], laws)).failed


def test_two_partitions_and_explicit_interpolation():
    from src.harness.obligations import matrix_hint, paired_transform

    laws = compile_laws(
        "scale(X, Z) is batch invariant.\nquery(X, y, Z) is batch invariant."
    )
    assert "training X" in matrix_hint(laws)
    assert not matrix_hint(laws[:1])
    wrong = """import numpy as np
def scale(a,b):
    d=np.percentile(b,75,axis=0,method="lower")
    d[d==0]=1
    return a/d,d
def query(x,y,z):
    p,_=scale(x,x)
    q,_=scale(z,x)
    return y[((p[:,None,:]-q)**2).sum(-1).argmin(0)]"""
    failed = [laws[0].label]
    assert not paired_transform(wrong.replace("d[d==0]", "a[d==0]"), laws, failed)
    assert "lower" in paired_transform(wrong, laws, failed)[0]
    best = paired_transform(wrong, laws, failed, task="use linear interpolation.")[0]
    assert "'linear'" in best and "lower" not in best and "scale(x, z)" in best
    assert not asyncio.run(probe(best, laws)).failed


def test_stage_wiring():
    from src.harness.contracts import Allocation, Evidence, discover
    from src.harness.partitions import pipeline
    from src.harness.recursive import Candidate

    prompt = """def scale(X, Z) returns two matrices after subtracting the training mean and dividing by column spread. Use one for zero divisors.
def classify(X, y, Z) uses scale and finds the closest row.
scale(X, Z) is batch invariant.
classify(X, y, Z) is batch invariant.
classify(X, y, Z) chooses the first label when all training rows are identical."""
    source = "def scale(X, Z): return None\ndef classify(X, y, Z): return None"
    units = discover(source, prompt)[1]
    laws = compile_laws(prompt)
    flow = pipeline(prompt, laws, units)
    assert flow
    for bad in ["apply log then divide", "clip.", "round to two decimals"]:
        assert not pipeline(prompt.replace("mean", "mean and " + bad), laws, units)
    assert not flow.adapt("classify", "def classify(X,y,Z): return scale(X,Z)")
    assert not flow.adapt("scale", "def scale(X,Z): return X,Z")
    assert not flow.adapt("scale", "def scale(X): return 1,1\nprint(0)")
    assert not flow.adapt("scale", "def scale(X): yield 0,1")
    assert not flow.adapt("scale", "def scale(X): global a")

    async def dispatch(parent, jobs):
        assert {job.context["target_function"] for job in jobs} == {"scale", "classify"}
        replies = []
        for j in jobs:
            name = j.context["target_function"]
            assert set(j.context) == {"stage_task", "target_function"}
            assert "def scale(X, Z)" not in j.context["stage_task"]
            reply = {
                "scale": "def scale(X): return X.mean(0),X.std(0)",
                "classify": "def classify(X,y,Z): return y[((X[:,None]-Z)**2).sum(2).argmin(0)]",
            }[name]
            replies.append((name, reply))
        return replies

    async def check(actor, text):
        result = await probe(text, laws)
        return Evidence(
            Candidate(actor, text, not result.failed), result.passed, result.failed
        )

    policy = Allocation(4, 2, 2)
    result = asyncio.run(
        policy.solve(
            Evidence(
                Candidate("main", source, False),
                failed=frozenset(l.label for l in laws),
            ),
            units,
            dispatch,
            check,
            lambda _: 4,
            task=prompt,
            adaptive=True,
            coordinated=True,
        )
    )
    assert result.passed and "X, Z = scale(X, Z)" in result.source
    assert "offset, divisor = _fit(X)" in result.source
    assert policy.left == 2


def test_truncated_delivery_retries_once_under_existing_budget(tmp_path, monkeypatch):
    from test_swarm_search import Script, run

    from src.coding.model import OutputBudgetExceeded
    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        fail_twice = False

        async def __call__(self, messages, schema, effort):
            result = await super().__call__(messages, schema, effort)
            if self.n >= 3:
                assert result.action == "finish"
                if self.n == 4:
                    assert "previous reply was truncated" in messages[0]["content"]
                if self.n == 3 or self.fail_twice:
                    raise OutputBudgetExceeded({"reasoning_tokens": 0}, "partial reply")
            return result

    for n, twice, status in [
        (4, False, "done"),
        (4, True, "paused"),
        (3, False, "paused"),
    ]:
        model = Model(original="pass", proposals=())
        model.fail_twice = twice
        root = tmp_path / (status + str(n))
        _, r = run(
            root,
            model,
            swarm_policy="recursive",
            orchestration={
                "enabled": True,
                "decision": {"max_calls": 0},
                "max_nodes": 3,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": n,
                    "integration_calls": 2,
                    "consult_after": 0,
                },
            },
        )
        assert model.n == n and r["status"] == status
        assert (root / "answer.txt").read_text() == "pass"
        assert "partial reply" not in r["final_answer"]
