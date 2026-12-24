"""Transfer suite. The temporary root contains only project sources and the public test."""

import asyncio
import csv
import hashlib
import json
import shutil
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.project_compare import evaluate
from experiments.project_compare.projects import HEADER, Project
from experiments.swarm_policy.projects import ML_TEST, predict_in_sandbox
from src.coding.harness import Workspace
from src.coding.lean import verify

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "tmp/swarm_data"
VERSIONS = {
    "numpy": "2.4.6",
    "requests": "2.34.2",
    "idna": "3.11",
    "markupsafe": "3.0.3",
}
SWE = {
    "requests": (
        "structures.py",
        "field_patch.py",
        """Extend Requests with patch(headers, changes). Return a new requests.structures.CaseInsensitiveDict.
headers is a CaseInsensitiveDict of string fields. changes is a single-pass iterable of (name, value)
pairs. Process in order, matching names case insensitively. A None value deletes that key if present.
For updates keep position, use most recent spelling and preserve empty strings. Re-added names move to
the end. Do not modify the input. Reject a name containing CR or LF or a string value containing CR or
LF with ValueError, even on a deletion or a later overwrite.""",
        """from requests.structures import CaseInsensitiveDict as Fields
from requests.field_patch import patch
h=Fields([("A","1"),("B","2")])
out=patch(h,iter([("a","3"),("B",None),("C","")]))
assert isinstance(out,Fields) and list(out.items())==[("a","3"),("C","")]
assert list(h.items())==[("A","1"),("B","2")]
""",
        """assert list(patch(h,iter([("A",None),("missing",None),("a","0"),("A","4")])).items())==[("B","2"),("A","4")]
assert list(patch(h,[("a",""),("b"," ")]).items())==[("a",""),("b"," ")]
assert patch(h,[]) is not h
for n,v in [('bad\rname',None),('x\n','ok'),('y','\rbad'),('v','a\nb')]:
    try: patch(h,iter([("B","changed"),(n,v),(n,"ok")]))
    except ValueError: pass
    else: raise AssertionError
assert list(h.items())==[("A","1"),("B","2")]
""".replace("\r", "\\r")
        .replace("x\n'", "x\\n'")
        .replace("a\nb", "a\\nb"),
    ),
    "markupsafe": (
        "__init__.py",
        "join_lines.py",
        """Create join_lines(items, separator) in MarkupSafe. Return a Markup instance. Consume an iterable once.
Skip only None. Escape each untrusted item and separator as MarkupSafe would. Trust Markup and objects
implementing the __html__ protocol. Treat empty strings, zero and False as items. Never escape already
trusted HTML again. Emit the separator between retained items only. An empty result is still Markup.""",
        """from markupsafe import Markup, escape
from markupsafe.join_lines import join_lines
r=join_lines(iter(['a&',None,Markup('<b>')]),'<')
assert isinstance(r,Markup) and str(r)=='a&amp;&lt;<b>'
assert str(join_lines([],','))==''
""",
        """class Safe:
    def __html__(self): return "<i>safe</i>"
    def __str__(self): raise AssertionError
for values,sep in [([Safe(),0,False,'',None,'<i>'],Markup('<br>')),([None,1,2],Safe()),([None,None],'&'),(['','',None],' '),(["'",'"'],'&')]:
    expected=str(escape(sep)).join(str(escape(x)) for x in values if x is not None)
    value=join_lines(iter(values),sep)
    assert isinstance(value,Markup) and str(value)==expected
""",
    ),
    "idna": (
        "core.py",
        "canonical.py",
        """Implement unique_hosts(names) in idna. Accept a one-shot iterable of Unicode domain names.
Normalize each with this package's IDNA encoding using UTS46, STD3 rules, non-transitional processing.
Strip surrounding whitespace before encoding and remove one optional trailing root dot after encoding.
Return a list of unique lower-case ASCII strings in first-seen order. Skip invalid domains, empty names,
and non-string elements. Never repair interior empty labels or repeated trailing dots.""",
        """from idna.canonical import unique_hosts
assert unique_hosts(iter([' Example.COM. ','example.com','bücher.example','a..b','']))==['example.com','xn--bcher-kva.example']
""",
        """assert unique_hosts([None,1,[],b'bad',True,' . ', 'bad..','-bad','_srv.test','a.b..','x'*64+'.net'])==[]
assert unique_hosts(iter(['faß.de','FASS.DE','FAß.DE.','ｅｘａｍｐｌｅ。ＣＯＭ。','EXAMPLE.com','xn--fa-hia.de']))==['xn--fa-hia.de','fass.de','example.com']
assert unique_hosts(['B.a','a.b','b.a','c.c','a.B.'])==['b.a','a.b','c.c']
""",
    ),
}
ML = {
    "digits": (
        "digits.csv.gz",
        "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22",
        0.91,
        "classification of handwritten digits from 64 pixel intensities",
    ),
    "penguins": (
        "penguins.csv",
        "e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1",
        0.88,
        "classification of penguin species from four measurements in different units",
    ),
    "mpg": (
        "mpg.csv",
        "c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a",
        3.25,
        "regression of fuel economy from six numeric vehicle features in different units",
    ),
}
PROOFS = {
    "ancestor": (
        "swarm_trials/Graph.lean",
        "SwarmGraph",
        """theorem projectGoal {p : Parents} {v : Current} {x y z : Nat}
    (xs : List Nat) (m : x ∈ scan p v xs)
    (hy : Depends p x y) (hz : Depends p x z) :
    v y = true ∧ v z = true := by""",
    ),
    "lineage": (
        "verified_extension/Extension.lean",
        "Extension",
        """theorem projectGoal {T D X : Type} (w : World T D X) (lib : List T)
    (ds : List D) (d : D) (h : Valid w lib) :
    Valid w (admit w (publish w lib ds) d) ∧ lib ⊆ admit w (publish w lib ds) d := by""",
    ),
    "charge": (
        "component_search/Reuse.lean",
        "Reuse",
        """theorem projectGoal {K : Type} [DecidableEq K] (c : K → Nat) (x : K)
    (trace catalog : List K) (uniq : trace.Nodup)
    (inside : ∀ k ∈ trace, k ∈ catalog) (seen : x ∈ trace) :
    c x + charge c (trace.erase x) ≤ charge c catalog := by""",
    ),
}
SEEDS = (2721, 6217, 11027, 35461, 88741)
CASES = (
    "requests",
    "digits",
    "ancestor",
    "markupsafe",
    "penguins",
    "lineage",
    "idna",
    "mpg",
    "charge",
)


def split(root, case, seed):
    file, sha, *_ = ML[case]
    path = DATA / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Dataset hash mismatch")
    if case == "digits":
        xy = np.loadtxt(path, delimiter=",")
        x, y = xy[:, :-1], xy[:, -1]
    else:
        columns = [2, 3, 4, 5] if case == "penguins" else [1, 2, 3, 4, 5, 6]
        with path.open() as stream:
            reader = csv.reader(stream)
            next(reader)
            rows = [r for r in reader if all(r[i] for i in [0, *columns])]
        x = np.array([[float(r[j]) for j in columns] for r in rows])
        y = np.array([r[0] for r in rows])
    rng = np.random.default_rng(seed)
    tr, te = np.split(rng.permutation(len(y)), [int(len(y) * 0.75)])
    if case == "mpg":
        y = y.astype(float)
    else:
        keys, index = np.unique(y, return_inverse=True)
        codes = rng.permutation(np.arange(len(keys)) * 17 + 7)
        if seed != SEEDS[0]:
            codes -= 31
        y = codes[index]
    np.savez(root / "features.npz", X=x[tr], y=y[tr], X_test=x[te])
    return y[te]


def build(root, case):
    if case in SWE:
        ref, target, goal, script, _ = SWE[case]
        dist = distribution(case)
        if dist.version != VERSIONS[case]:
            raise ValueError("Wrong package")
        for file in dist.files:
            if file.parts[0] != case or file.suffix != ".py" or ".." in file.parts:
                continue
            path = root / file
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(file), path)
        (root / "public.py").write_text(HEADER + script)
        return Project(case, "swe", goal, case + "/" + target, case + "/" + ref)
    if case in ML:
        _, _, threshold, description = ML[case]
        goal = (
            "Implement a NumPy predictor for "
            + description
            + ". Write predict(X, y, X_test). X and X_test are finite float matrices with examples in rows, "
            "y is a 1D training target array. Return a deterministic 1D NumPy vector in test row order. "
            "Fit only on training data, no file reads or input mutation. "
            + (
                f"Require mean absolute error at most {threshold}."
                if case == "mpg"
                else f"Labels are arbitrary integer codes including negative values. Predict these original integer codes with accuracy at least {threshold}."
            )
            + " The threshold applies to each of five train/test splits. Only NumPy and math are needed."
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
        if case in SWE:
            return await evaluate.execute(
                p,
                root,
                (root / "public.py").read_text() + ("" if public else SWE[case][4]),
            )
        if case in PROOFS:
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
                res = await asyncio.wait_for(
                    verify(ws, "lean:Final.lean#" + ns + ".projectGoal"), 35
                )
            finally:
                ws._scratch.cleanup()
            text = (
                res["output"]
                .replace(str(root), "PROJECT")
                .replace(str(Path.home()), "HOME")
            )
            if any(
                k in text
                for k in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
            ):
                raise RuntimeError("Sandbox unavailable")
            return {
                "ok": res["ok"],
                "output": text[-1800:],
                "axioms": res.get("axioms"),
            }
        metrics = []
        for seed in SEEDS[:1] if public else SEEDS:
            y = split(root, case, seed)
            result = await predict_in_sandbox(root, (root / "public.py").read_text())
            if not result["ok"]:
                return result
            try:
                (line,) = [
                    v for v in result["output"].splitlines() if v.startswith("OUTPUT ")
                ]
                pred = np.asarray(json.loads(line[7:]))
                if (
                    pred.shape != y.shape
                    or pred.dtype.kind not in ("ifu" if case == "mpg" else "iu")
                    or not np.isfinite(pred).all()
                ):
                    raise ValueError()
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "output": "Expected one numeric prediction vector of the required dtype",
                }
            score = float(
                np.mean(np.abs(pred - y)) if case == "mpg" else np.mean(pred == y)
            )
            metrics.append(score)
        ok = (
            max(metrics) <= ML[case][2]
            if case == "mpg"
            else min(metrics) >= ML[case][2]
        )
        return {
            "ok": ok,
            "metrics": metrics,
            "output": ("MAE " if case == "mpg" else "accuracy ") + str(metrics[0]),
        }
