"""Post-hoc differential checks with a discrete-time oracle, offline only."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .chain import ARMS, HEADER, TASKS, digest, evaluate, tt

# Time-slot sets give a small independent oracle without using interval merging.
ORACLE = """
import random
rng=random.Random(437891)
def blocks(slots):
    out=[]
    for t in sorted(slots):
        if out and out[-1][1]==t:
            out[-1]=(out[-1][0],t+1)
        else:
            out.append((t,t+1))
    return out

def expected_booking(slots,requests):
    lower=-4
    result=[]
    for d in requests:
        found=next((x for x in range(lower,13) if slots.issuperset(range(x,x+d))),None)
        if found is None:
            result.append(None)
        else:
            lower=found+d
            result.append((found,lower))
    return result

def compare(sut,level,count):
    failures=[0,0]
    for _ in range(count):
        busy=[tuple(sorted(rng.choices(range(-7,17),k=2))) for _ in range(rng.randrange(9))]
        wants=[rng.randint(1,12) for _ in range(rng.randrange(1,9))]
        taken={i for a,b in busy for i in range(a,b)}
        free=set(range(-4,13))-taken
        expected=[blocks(taken),blocks(free),expected_booking(free,wants)][level]
        for j,wrap in enumerate((list,iter)):
            args=[(wrap(busy),),(wrap(busy),-4,13),(wrap(busy),-4,13,wrap(wants))][level]
            try:
                if sut(*args)!=expected:
                    failures[j]+=1
            except Exception:
                failures[j]+=1
    print('MISMATCH_COUNTS',*failures)
"""
N = 160


async def probe(i, sources):
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for project, source in zip(TASKS[: i + 1], sources, strict=True):
            if evaluate.validate(project, source):
                return {"invalid": True}
            (root / project.target).write_text(source)
        name = ("fuse", "gaps", "book")[i]
        module = Path(TASKS[i].target).stem
        check = f"\nfrom {module} import {name}\ncompare({name},{i},{N})"
        result = await evaluate.execute(TASKS[i], root, HEADER + ORACLE + check)
        lines = [
            s for s in result["output"].splitlines() if s.startswith("MISMATCH_COUNTS ")
        ]
        if not result["ok"] or len(lines) != 1:
            return {"invalid": True}
        _, lists, iters = lines[0].split()
        return {"list_errors": int(lists), "iterator_errors": int(iters)}


async def main(folder):
    result = {
        "trials_per_input_kind": N,
        "oracle": digest(Path(__file__).read_bytes()),
        "arms": {},
    }
    for arm in ARMS:
        prefix = []
        rows = []
        for i in range(len(TASKS)):
            artifact = folder / f"{arm}-{i}.json"
            if not artifact.is_file():
                break
            row = json.loads(artifact.read_text())
            if digest(row["source"].encode()) != row["hash"]:
                raise ValueError("Changed candidate")
            if not row["public"] or row["status"] != "done":
                break
            prefix.append(row["source"])
            rows.append(await probe(i, prefix))
        result["arms"][arm] = rows
    print(result)
    path = folder / "stress.json"
    if path.exists():
        if result != json.loads(path.read_text()):
            raise ValueError("Replay mismatch")
    else:
        tt.save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    asyncio.run(main(parser.parse_args().folder))
