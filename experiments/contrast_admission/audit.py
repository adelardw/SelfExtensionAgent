"""Replay the chosen and missed candidates separately after sealing."""

import asyncio
import json
import sys
from .run import manifest, RUNS, HERE, d, items
from experiments.contrast_peer.cohort import pool
from experiments.contrast_repair.dataset import check, decode


def seal(data):
    p = manifest(data)
    if p != json.loads((HERE / "plan.json").read_bytes()):
        raise ValueError("plan")
    files = {}
    for k, m, a in p["jobs"]:
        id = f"{k}-{m}-{a}"
        raw = (RUNS / (id + ".json")).read_bytes()
        r = json.loads(raw)
        if r["job"] != [k, m, a] or r["seed"] != d.F(data[k, m]["seeds"][m]):
            raise ValueError("job")
        files[id] = d.g.sha(raw)
    if len(files) != 4 * len(data):
        raise ValueError("coverage")
    return files


async def audit(data):
    sealed = seal(data)
    if sealed != json.loads((HERE / "seal.json").read_bytes()):
        raise ValueError("seal")
    tasks = pool()
    sem = asyncio.Semaphore(3)

    async def work(k):
        async with sem:
            r = tasks[k]
            _, held = d.g.split(r)
            st, y = await d.score.execute(
                r["prompt"] + r["canonical_solution"], r["entry_point"], held
            )
            if st != "ok":
                raise ValueError("reference")
            scores = {}
            for key, sha in sealed.items():
                if key.rsplit("-", 2)[0] != k:
                    continue
                raw = (RUNS / (key + ".json")).read_bytes()
                if d.g.sha(raw) != sha:
                    raise ValueError("drift")
                task, model, arm = json.loads(raw)["job"]
                v = data[task, model]
                for h, source in json.loads(raw)["sources"].items():
                    if h in scores:
                        continue
                    if h != d.F(source):
                        raise ValueError("revision")
                    a, public = await check(k, v["fn"], source, decode(v["tests"]))
                    b, flags = await check(
                        k, v["fn"], source, list(zip(held, y, strict=True))
                    )
                    scores[h] = dict(
                        public=public,
                        status=[a, b],
                        passed=sum(flags),
                        total=len(flags),
                    )
            return k, scores

    out = dict(await asyncio.gather(*(work(k) for k in sorted({k for k, m in data}))))
    path = HERE / "grades.json"
    if not path.exists():
        d.g.write(path, out)
    elif out != json.loads(path.read_bytes()):
        raise ValueError("grade drift")
    print("rechecked", sum(map(len, out.values())))


if __name__ == "__main__":
    data = dict(items())
    if sys.argv[1:] == ["seal"]:
        d.g.write(HERE / "seal.json", seal(data))
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(audit(data))
    else:
        raise ValueError("phase")
