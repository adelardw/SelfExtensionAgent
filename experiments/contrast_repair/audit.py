"""Re-run the sealed programs with panels withheld from all three arms."""

import asyncio
import json
import sys
from .dataset import HERE, check, decode, failures, g, quix, score
from .run import F, RUNS, plan


def read(key):
    path = RUNS / (key + ".json")
    return json.loads(path.read_text()), g.sha(path.read_bytes())


def seal(data):
    p = json.loads((HERE / "plan.json").read_text())
    if p != plan(data):
        raise ValueError("design drift")
    result = {}
    for job in p["jobs"]:
        key = "-".join(job)
        r, h = read(key)
        k, m, _ = job
        if (
            r["job"] != job
            or r["seed"] != F(data[k]["seeds"][m])
            or any(F(s) != d for d, s in r["sources"].items())
        ):
            raise ValueError("receipt mismatch")
        if r["final"] is not None and r["final"] not in r["sources"]:
            raise ValueError("missing final")
        result[key] = h
    return result


async def main():
    data = json.loads((HERE / "public.json").read_text())
    frozen = seal(data)
    if sys.argv[1:] == ["seal"]:
        return g.write(HERE / "seal.json", frozen)
    if sys.argv[1:] != ["grade"] or frozen != json.loads(
        (HERE / "seal.json").read_text()
    ):
        raise ValueError("not sealed")
    quix_data = {k: tests for k, _, _, tests in quix()}
    natural = {k: r for k, r, _ in failures()}
    sem = asyncio.Semaphore(3)

    async def work(k, d):
        async with sem:
            public = decode(d["tests"])
            if k in natural:
                r = natural[k]
                x, h = g.split(r)
                state, y = await score.execute(
                    r["prompt"] + r["canonical_solution"], d["fn"], h
                )
                assert state == "ok"
                hidden = list(zip(h, y, strict=True))
            else:
                hidden = [t for i, t in enumerate(quix_data[k]) if i not in d["ids"]]
            assert len(hidden) == d["held"] > 0
            if set(repr(x) for x, _ in public) & set(repr(x) for x, _ in hidden):
                raise ValueError("overlapping inputs")
            scores = {}
            for key, digest in frozen.items():
                if key.rsplit("-", 2)[0] != k:
                    continue
                row, h = read(key)
                if h != digest:
                    raise ValueError("post-seal change")
                for id, source in row["sources"].items():
                    if id in scores:
                        continue
                    a, pa = await check(k, d["fn"], source, public)
                    b, pb = await check(k, d["fn"], source, hidden)
                    scores[id] = {"public": pa, "held": pb, "status": [a, b]}
            return k, scores

    results = dict(await asyncio.gather(*(work(k, d) for k, d in data.items())))
    path = HERE / "grades.json"
    if not path.exists():
        g.write(path, results)
    elif results != json.loads(path.read_text()):
        raise ValueError("score drift")
    print("graded", len(results), sum(map(len, results.values())))


if __name__ == "__main__":
    asyncio.run(main())
