"""Six held-out tasks. Only the public inputs and the designated source are staged."""

import asyncio
import json
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.project_compare import evaluate
from experiments.project_compare.projects import HEADER, Project, digest
from src.coding.harness import Workspace
from src.coding.lean import verify

ROOT = Path(__file__).parent
VERSIONS = {
    "jinja2": "3.1.6",
    "packaging": "26.0",
    "numpy": "2.4.6",
    "matplotlib": "3.10.9",
}
MAPS = {
    "height": (
        "jacksboro_fault_dem.npz",
        "elevation",
        "d493f50a33e82a4420494c54d1fca1539d177bdc27ab190bc5fe6e92f62fb637",
    ),
    "coast": (
        "topobathy.npz",
        "topo",
        "0244e03291702df45024dcb5cacbc4f3d4cb30d72dfa7fd371c4ac61c42b4fbf",
    ),
}
PROOFS = {
    "reserve": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal {cap keep : Nat} {u : Usage}
    (h : Reachable cap keep u) (slot : 0 < auxiliaryLeft cap keep u) :
    Reachable cap keep ⟨u.main + min 3 keep, u.aux + 1⟩ := by""",
    ),
    "selection": (
        "swarm_trials/Selection.lean",
        "CheckedSearch",
        """theorem projectGoal {α : Type} (check : α → Bool) (draft : α)
    (pool : List α) (pick : Nat) (bad : check draft = false)
    (ok : check (choose true check draft pool pick) = true) :
    ∃ x ∈ pool, check x = true ∧ x ≠ draft := by""",
    ),
}
SWE = {
    "packaging": (
        "version.py",
        (
            "Add packaging/channels.py with choose(tags, spec, *, allow_pre=False). Inputs are a one-shot iterable "
            "of strings and a valid packaging specifier string. Use packaging.version.Version and SpecifierSet. "
            "Skip invalid versions. Return the original spelling of the highest satisfying version, or None. "
            "If allow_pre is false exclude prerelease and dev releases even when the spec mentions one. If true include them. "
            "Retain the first spelling on ties. Include post and local releases with normal packaging ordering."
        ),
        """from packaging.channels import choose
assert choose(iter(['broken','v1.0','1.0.0','1.9rc1']),'>=1,<2')=='v1.0'
assert choose(['1.0','1.1rc1'],'>=1',allow_pre=True)=='1.1rc1'
assert choose([], '') is None
""",
    ),
    "jinja2": (
        "filters.py",
        (
            "Add jinja2/group_runs.py exposing install(env) to register a Jinja2 filter named runs. "
            "Usage in templates: rows|runs('user.name') or rows|runs. Return a list of (key,list_of_original_items) "
            "for CONSECUTIVE equal keys without sorting. Default uses each item itself. Attribute paths must use the active "
            "environment's normal nested attribute and numeric-index resolution via make_attrgetter. Signature in templates "
            "is runs(attribute=None, default=None, case_sensitive=False). Replace missing values with the default when "
            "provided. Case-insensitive grouping uses casefold on strings only, retaining the first original key. "
            "Work on iterators, do not mutate inputs. Register on the given environment only."
        ),
        """from jinja2 import Environment
from jinja2.group_runs import install
env=Environment()
install(env)
def run(rows,**kw):
    return env.call_filter('runs',iter(rows),kwargs=kw)
assert run(['A','a','B','a'])==[('A',['A','a']),('B',['B']),('a',['a'])]
assert run([])==[]
rows=[{'a':{'b':2}},{'a':{'b':2}}]
assert run(rows,attribute='a.b')==[(2,rows)]
""",
    ),
}
EXTRA = {
    "packaging": """assert choose(['v2.0a2','2.0.dev3'],'>=2.0.dev1') is None
assert choose(['1.0+cpu','1.0+cuda','1.0.post1'],'==1.0')=='1.0+cuda'
assert choose(iter(['bad','','2.1','2.1.0','v2.1']), '!=2.2,~=2.0')=='2.1'
assert choose(['v2.0','1!1.0','1!0.9'], '')=='1!1.0'
assert choose(['2.0rc1','2.0.dev3'],'>=2.0.dev1',allow_pre=True)=='2.0rc1'
assert choose(['v1.0','1.0.post1','1.1.1'],'<1.1')=='1.0.post1'
assert choose(['0.9.9','oops'],'>=1') is None
""",
    "jinja2": """assert 'runs' not in Environment().filters
assert run(['ß','SS'])==[('ß',['ß','SS'])]
assert run(['X','x'],case_sensitive=True)==[('X',['X']),('x',['x'])]
assert run([1,1,2,1])==[(1,[1,1]),(2,[2]),(1,[1])]
rows=[{'a':['Z']},{'a':['z']},{},{}]
assert run(rows,attribute='a.0',default='?')==[('Z',rows[:2]),('?',rows[2:])]
assert rows==[{'a':['Z']},{'a':['z']},{},{}]
assert env.from_string("{% for k,v in x|runs %}{{k}}{{v|length}}{% endfor %}").render(x=iter(['a','A','a','b']))=='a3b1'
""",
}
ML_TEST = """import numpy as np, json
from predictor import predict
with np.load('features.npz') as data:
    x,y,z = [data[k] for k in ('X','y','X_test')]
saved=[v.copy() for v in (x,y,z)]
pred=np.asarray(predict(x,y,z))
assert pred.shape==(len(z),) and pred.dtype.kind in 'iuf' and np.isfinite(pred).all()
assert np.array_equal(pred,predict(x,y,z))
assert all(np.array_equal(a,b) for a,b in zip(saved,(x,y,z)))
print('OUTPUT',json.dumps(pred.tolist()))
"""
CASES = ("packaging", "height", "reserve", "jinja2", "coast", "selection")
SEEDS = (11, 39, 71, 107, 139)


def split(root, case, seed):
    file, key, sha = MAPS[case]
    path = distribution("matplotlib").locate_file(
        "matplotlib/mpl-data/sample_data/" + file
    )
    assert digest(path.read_bytes()) == sha
    with np.load(path) as raw:
        grid = raw[key]
    rng = np.random.default_rng(seed)
    idx = rng.choice(grid.size, 1200, replace=False)
    x = np.array(np.unravel_index(idx, grid.shape)).T.astype(float)
    y = grid.ravel()[idx].astype(float)
    if case == "coast":
        a, b = rng.choice([17, 28, 63, 94, 105], 2, replace=False)
        y = np.where(y > 0, a, b)
    np.savez(root / "features.npz", X=x[:1000], y=y[:1000], X_test=x[1000:])
    return y[1000:]


def build(root, case):
    if case in SWE:
        ref, goal, script = SWE[case]
        dist = distribution(case)
        assert dist.version == VERSIONS[case]
        for file in dist.files:
            if file.parts[0] != case or file.suffix != ".py" or ".." in file.parts:
                continue
            path = root / file
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(file), path)
        (root / "public.py").write_text(HEADER + script)
        return Project(
            case,
            "swe",
            goal,
            case + ("/channels.py" if case == "packaging" else "/group_runs.py"),
            case + "/" + ref,
        )
    if case in MAPS:
        target = (
            "classification of land versus water on real topography. Labels are arbitrary integer codes. "
            "Return original integer codes. Accuracy must be at least 0.87 on each split."
            if case == "coast"
            else "regression of elevation on a real terrain grid. Return numeric elevations. "
            "Mean absolute error must be at most 60 on each split."
        )
        goal = (
            "Build a NumPy predictor for "
            + target
            + " Create predictor.py with predict(X, y, X_test). X is a float "
            "array of 1000 training (row, column) coordinates, y is a 1D training target array, X_test is an array "
            "of unseen coordinates on the same grid. Return a deterministic 1D NumPy vector in test row order. "
            "Use local spatial information. No external data, file reads, input mutation or hardcoded predictions."
        )
        split(root, case, SEEDS[0])
        (root / "public.py").write_text(HEADER + ML_TEST)
        return Project(case, "ml", goal, "predictor.py", "public.py")
    path, ns, stmt = PROOFS[case]
    (root / "Library.lean").write_bytes((ROOT.parent / path).read_bytes())
    (root / "Goal.lean").write_text("namespace " + ns + "\n" + stmt + "\n")
    goal = (
        f"Prove this new Lean 4.33.1 theorem in namespace {ns} using declarations in Library.lean. "
        "Write proof.txt with only the tactic body after := by. Indent each line by two spaces. "
        "No commands, imports, options, sorry, admit, axioms, markdown or theorem header. The goal is\n"
        + stmt
    )
    return Project(case, "math", goal, "proof.txt", "Library.lean")


async def grade(case, code, public):
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        p = build(root, case)
        problem = evaluate.validate(p, code)
        if problem:
            return {"ok": False, "output": problem}
        (root / p.target).write_text(code)
        if p.domain == "math":
            ns = PROOFS[case][1]
            body = (
                (root / p.reference).read_text()
                + "\n"
                + (root / "Goal.lean").read_text()
                + code
                + "\nend "
                + ns
                + "\n"
            )
            (root / "Final.lean").write_text(body)
            session = root / ".sea" / "check"
            session.mkdir(parents=True)
            ws = Workspace(root, session, {})
            try:
                result = await asyncio.wait_for(
                    verify(ws, "lean:Final.lean#" + ns + ".projectGoal"), 35
                )
            finally:
                ws._scratch.cleanup()
            text = (
                result["output"]
                .replace(str(root), "PROJECT")
                .replace(str(Path.home()), "HOME")
            )
            if any(
                s in text
                for s in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
            ):
                raise RuntimeError("Sandbox or toolchain unavailable")
            return {
                "ok": result["ok"],
                "output": text[-1900:],
                "axioms": result.get("axioms"),
            }
        script = (root / "public.py").read_text()
        if p.domain == "swe":
            return await evaluate.execute(
                p, root, script if public else script + EXTRA[case]
            )
        metrics = []
        for seed in SEEDS[:1] if public else SEEDS:
            y = split(root, case, seed)
            result = await predict_in_sandbox(root, script)
            if not result["ok"]:
                return result
            try:
                (line,) = [
                    v for v in result["output"].splitlines() if v.startswith("OUTPUT ")
                ]
                pred = np.asarray(json.loads(line[7:]))
                assert (
                    pred.shape == y.shape
                    and pred.dtype.kind in ("iu" if case == "coast" else "ifu")
                    and np.isfinite(pred).all()
                )
            except (ValueError, TypeError, AssertionError):
                return {
                    "ok": False,
                    "output": "Expected a finite prediction vector in the required dtype",
                }
            score = float(
                np.mean(pred == y) if case == "coast" else np.abs(pred - y).mean()
            )
            metrics.append(score)
        ok = min(metrics) >= 0.87 if case == "coast" else max(metrics) <= 60
        return {
            "ok": ok,
            "output": ("accuracy " if case == "coast" else "MAE ") + str(metrics[0]),
            "metrics": metrics,
        }


async def predict_in_sandbox(root, script):
    # The common grader truncates output to 2200 bytes. Float vectors can be longer.
    session = root / ".sea" / "check"
    session.mkdir(parents=True, exist_ok=True)
    ws = Workspace(root, session, {})
    try:
        (root / "test_entry.py").write_text(script + "\nprint('ACCEPTANCE_END')\n")
        result = await ws.command(
            [sys.executable, "-I", "-B", "test_entry.py"], timeout=15
        )
    finally:
        ws._scratch.cleanup()
    text = (
        result["output"].replace(str(root), "PROJECT").replace(str(Path.home()), "HOME")
    )
    if (
        result.get("exit_code") == -1
        or "sandbox_apply" in text
        or "sandbox-exec:" in text
    ):
        raise RuntimeError("Sandbox unavailable")
    return {
        "ok": result["ok"] and text.strip().endswith("ACCEPTANCE_END"),
        "output": text,
    }
