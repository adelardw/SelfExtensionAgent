"""Regrade immutable submissions with the current verifier, plus exploratory edge checks."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare.projects import HEADER

from . import run
from .followup import OUT, lock
from .projects import EXTRA, ROOT, build, evaluate, grade

SCENARIOS = {
    "packaging": """assert choose(['1.0+cpu','1.0+gpu'], '==1.0+cpu') == '1.0+cpu'
assert choose(['1.0.post1','1.0.post2'],'==1.0.post1')=='1.0.post1'
assert choose(['1.0a1','1.1rc1'],'>=1.0a1',allow_pre=True)=='1.1rc1'
assert choose(['v1.0','1.0','1.0.0'],'>=0')=='v1.0'
""",
    "jinja2": """assert run([None,None,'x',None])==[(None,[None,None]),('x',['x']),(None,[None])]
assert run([{'a':[0]},{'a':[0]}],attribute='a.0')==[(0,[{'a':[0]},{'a':[0]}])]
""",
    "coast": """from predictor import predict
import numpy as np
with np.load('features.npz') as data:
    x,y,z = [data[k] for k in ('X','y','X_test')]
labels = np.where(y == y.min(),-41,9)
out = np.asarray(predict(x,labels,z))
assert out.shape==(len(z),) and out.dtype.kind in "iu" and set(out)=={-41,9}
""",
    "height": """from predictor import predict
import numpy as np
with np.load('features.npz') as data:
    x,y,z = [data[k] for k in ('X','y','X_test')]
assert np.allclose(predict(x,y,z), predict(x,y,z[::-1])[::-1])
""",
}


async def extra_check(case, source):
    if case not in SCENARIOS:
        return None
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        p = build(root, case)
        if evaluate.validate(p, source):
            raise ValueError("Invalid source in previously accepted submission")
        (root / p.target).write_text(source)
        header = (
            (root / "public.py").read_text() + EXTRA[case]
            if p.domain == "swe"
            else HEADER
        )
        result = await evaluate.execute(p, root, header + SCENARIOS[case])
        return result["ok"]


def read(folder):
    scores = json.loads((folder / "scores.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, value in summary["sha256"].items():
        file = (
            folder if name in {"scores.json", "manifest.json"} else folder / "runs"
        ) / name
        if run.digest(file.read_bytes()) != value:
            raise ValueError("Checksum mismatch")
    if manifest["plan"] != [s["job"] for s in scores]:
        raise ValueError("Missing or reordered trial")
    for grade_row in scores:
        name = "-".join(map(str, grade_row["job"]))
        row = json.loads((folder / f"runs/{name}.json").read_bytes())
        if row["sha"] != run.digest(row["source"].encode()):
            raise ValueError("Changed submission")
        yield name, row, grade_row


async def audit(folder):
    results = {}
    for name, row, score in read(folder):
        verdict = await grade(row["case"], row["source"], False)
        passed = verdict["ok"] and row["public"] and row["status"] == "done"
        if (
            verdict["ok"] != score["accepted"]
            or passed != score["passed"]
            or verdict.get("metrics") != score["metrics"]
            or verdict.get("axioms") != score["axioms"]
        ):
            raise ValueError("Regrading disagreement " + name)
        results[name] = {
            "strict": passed,
            "additional_check": await extra_check(row["case"], row["source"])
            if passed
            else None,
            "sha": row["sha"],
        }
    lock(folder / "audit.json", results)
    print(
        folder.name,
        len(results),
        "verified",
        [k for k, v in results.items() if v["additional_check"] is False],
    )


async def main():
    await audit(ROOT)
    for folder in (OUT, *(ROOT / name for name in ("focus", "repair", "guided"))):
        if (folder / "scores.json").exists():
            await audit(folder)


if __name__ == "__main__":
    asyncio.run(main())
