"""Exploratory counterexample intervention. Hypotheses designed AFTER pilot analysis."""

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial import run as field
from experiments.field_trial.checks import copy_deps, grade

from . import fork, ml_runtime, run, score
from .controls import GOOD
from .report import load_job, read, replace_ml
from .run import CASES, HERE, F, core

ROOT = HERE / "witness"
EXTRA = {
    "outage": """
def probe():
    graph=nx.path_graph(3)
    before=outage(graph.copy())
    graph.add_node(9)
    assert outage(graph)==before, "Adding an isolated node cannot change any edge loss. Count only pairs connected BEFORE deletion."
probe()
""",
    "target": """
def probe():
    # With all categories unique no category survives exclusion.
    x=np.arange(4)
    y=np.array([1.,5.,4.,8.])
    g=np.array([0,0,1,1])
    v=encode(x,y,g,2.)
    np.testing.assert_allclose(v,[6.,6.,3.,3.],err_msg="Unique categories must fall back to the mean outside this group")
    y[:2]+=100
    np.testing.assert_allclose(encode(x,y,g,2.)[:2],v[:2],err_msg="Excluded targets must not affect their own predictions")
probe()
""",
    "ranking": """
def probe():
    y=np.array([1,0,0])
    scores=np.ones(3)
    g=np.zeros(3,dtype=int)
    def f(Y): return macro_at_k(Y,scores,g,1)
    assert abs(f(y)-f(y[::-1]))<1e-8, "Permuting tied scores must not change expected precision"
    assert abs(f(y)+f(1-y)-1)<1e-8, "Complementing all labels complements expected precision, including a tie at the cutoff"
probe()
""",
    "backfill": """
def probe():
    ev=pd.DataFrame({'group':['x','y','x'],'t':[7,3,1]})
    qr=pd.DataFrame({'group':['y','x','x'],'t':[4,2,9]},index=[7,7,5])
    got=previous(ev,qr,3)
    np.testing.assert_array_equal(previous(ev,qr.iloc[::-1],3),got[::-1],err_msg="Permuting query rows must permute the output")
probe()
""",
}


def project(c):
    return replace(CASES[c], public=CASES[c].public + EXTRA[c], hidden="")


def inputs():
    orig = score.read_all()
    initial = {r["case"]: r["initial"] for r in orig}
    fresh = [load_job(ml_runtime.ROOT, j, initial) for j in ml_runtime.ORDER]
    return [
        r
        for r in replace_ml(orig, fresh)
        if r["public"] and r["final"] and r["case"] in EXTRA
    ]


def design():
    return {
        "script": F(Path(__file__).read_text()),
        "parent": F(run.manifest()),
        "fork": F(fork.plan(0)),
        "ml": F(ml_runtime.plan()),
        "sources": F(inputs()),
        "properties": EXTRA,
        "selection": "Every Qwen public final rejected by an additional property. Use identical input and extra feedback for both repair arms. Keep all other public finals in the offline check.",
        "criterion": "Original held-out acceptance on repaired final within fork caps. Diagnostic only: hand-written extra checks after seeing errors, no claim of generalization or autonomous test design.",
    }


async def freeze():
    plan = design()
    rows = []
    with TemporaryDirectory() as tmp:
        runtime = Path(tmp).resolve()
        copy_deps(runtime)
        for c in EXTRA:
            assert (await grade(project(c), GOOD[c], False, runtime))["ok"]
        for r in inputs():
            c = r["case"]
            key = r["final"]
            code = r["candidates"][key]
            assert (await grade(CASES[c], code, False, runtime))["ok"]
            result = await grade(project(c), code, False, runtime)
            rows.append(
                {
                    "case": c,
                    "arm": r["arm"],
                    "model": r["model_index"],
                    "key": key,
                    "ok": result["ok"],
                    "diagnostic": result["output"][-260:],
                }
            )
    plan["tests"] = rows
    plan["jobs"] = [
        [i, run.ARMS[(i + k) % 2]]
        for i, r in enumerate(rows)
        if r["model"] == 0 and not r["ok"]
        for k in (0, 1)
    ]
    ROOT.mkdir(exist_ok=True)
    core.guard_text(json.dumps(plan))
    core.freeze(ROOT / "plan.json", plan)
    print([(r["case"], r["model"], r["arm"], r["ok"]) for r in rows], plan["jobs"])


async def execute(plan, idx):
    i, a = plan["jobs"][idx]
    row = inputs()[i]
    c = row["case"]
    key = row["final"]
    initial = row["initial"]
    assert key == plan["tests"][i]["key"] and row["model_index"] == 0
    target = ROOT / str(i)
    target.mkdir(exist_ok=True)

    async def probe(spec, code, hidden, runtime):
        if hidden or spec != CASES[c]:
            raise ValueError("unexpected grading request")
        return await grade(project(c), code, False, runtime)

    with TemporaryDirectory() as tmp:
        src = Path(tmp)
        core.freeze(
            src / f"{c}-0-single.json", {"candidates": {key: row["candidates"][key]}}
        )
        with (
            patch.object(run, "RUNS", src),
            patch.object(
                run, "Lab", ml_runtime.WithDeps if row["domain"] == "ml" else run.Lab
            ),
            patch.object(field, "grade", probe),
        ):
            await fork.execute([c, 0, a], {"seeds": [[c, key, initial]]}, target)


async def live(plan):
    for idx, (i, a) in enumerate(plan["jobs"]):
        c = plan["tests"][i]["case"]
        if (ROOT / str(i) / f"{c}-0-{a}.state.json").exists():
            continue
        p = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "experiments.decision_trial.witness", "one", str(idx)
        )
        if await p.wait():
            raise RuntimeError("interrupted witness experiment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "live", "one"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "freeze":
        asyncio.run(freeze())
    else:
        plan = read(ROOT / "plan.json")
        if any(plan[k] != v for k, v in design().items()):
            raise ValueError("protocol mismatch")
        if args.action == "live":
            asyncio.run(live(plan))
        else:
            asyncio.run(execute(plan, args.index))
