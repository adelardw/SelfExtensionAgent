"""Post-hoc scaling audit of all classifiers, without inference or replacement."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from . import held, run
from .checks import copy_deps, grade
from .replicate import ROOT

# 12k thresholds x 12k observations makes a full metric re-fit per point visible.
SCALE = """
import time
n=12000
order=np.random.default_rng(945).permutation(n)
s=order.astype(float); y=(order%3==1).astype(int); w=1.+(order%5)
start=time.monotonic()
ts,values=curve(y,s,w)
elapsed=time.monotonic()-start
assert elapsed<=3.0
i=np.argsort(-s)
tp=np.cumsum(y[i]*w[i])
assert np.array_equal(ts,s[i]) and np.allclose(values,2*tp/(tp[-1]+np.cumsum(w[i])))
"""


async def main():
    c = replace(held.CASES["calibrate"], hidden=SCALE)
    scores = json.loads((ROOT / "scores.json").read_text())
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        if not (await grade(c, held.CONTROL["calibrate"], True, runtime))["ok"]:
            raise RuntimeError("scale control failed")
        for row in scores["rows"]:
            if row["case"] != "calibrate":
                continue
            p = ROOT / "runs" / run.path_for(row["case"], row["model"], row["arm"]).name
            record = json.loads(p.read_bytes())
            assert run.core.fingerprint(record) == row["hash"]
            ok = False
            if row["artifact"]:
                check = await grade(c, record["answer"], True, runtime)
                ok = check["ok"]
            rows.append(
                {
                    "model": row["model"],
                    "arm": row["arm"],
                    "original": row["ok"],
                    "graded_artifact": row["artifact"],
                    "scale": ok if row["artifact"] else None,
                    "strict": ok and row["ok"],
                }
            )
    run.core.freeze(
        ROOT / "scale.json",
        {"test": run.core.fingerprint(SCALE), "n": 12000, "seconds": 3, "rows": rows},
    )
    for row in rows:
        if row["graded_artifact"]:
            print(row)


if __name__ == "__main__":
    asyncio.run(main())
