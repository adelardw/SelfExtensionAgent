"""Fresh comparison, varying joint admission only. Attempts are never retried."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.recovery_cost import run as pilot
from experiments.recovery_cost.run import Case, run

ROOT = Path(__file__).parent.resolve() / "runs"
CASES = {
    "adjacent": Case(
        "algorithms",
        ("moves.py",),
        """Implement steps(x), minimum number of adjacent swaps to put all negative entries before all nonnegative entries of an integer list. Use O(n). Implement simulate(x) independently by actually swapping for small inputs.
steps(x) == simulate(x) for all integer lists.""",
        """from moves import steps,simulate
assert steps([1,-3,2,-4])==simulate([1,-3,2,-4])==3
assert steps([])==0""",
        """import itertools
for k in range(7):
 for a in itertools.product([-1,0,2],repeat=k):
  v=list(a)
  assert steps(v)==simulate(v)==sum(i>=0>j for i,j in itertools.combinations(a,2))
  assert v==list(a)
assert steps([0]*50000+[-1]*50000)==2500000000""",
    ),
    "segments": Case(
        "algorithms",
        ("segments.py",),
        """Implement count(x) in expected O(n) time. Count nonempty contiguous slices of integer list x having sum divisible by three. Implement enumerate_all(x) separately with nested loops.
count(x) == enumerate_all(x) for all integer lists.""",
        """from segments import count,enumerate_all
assert count([1,2,3])==enumerate_all([1,2,3])==3
assert count([])==0""",
        """import itertools
for k in range(7):
 for a in itertools.product([-2,0,4],repeat=k):
  v=list(a)
  assert count(v)==enumerate_all(v)==sum(sum(a[i:j])%3==0 for i in range(k) for j in range(i+1,k+1))
  assert v==list(a)
assert count([0]*50000)==1250025000""",
    ),
    "low_water": Case(
        "project",
        ("water.py", "audit.py"),
        """In water.py implement level(x), the smallest nonnegative starting balance for a list of integer transactions so no running balance is negative. In audit.py implement replay(x) independently by checking every prefix directly. Return an integer.
level(x) == replay(x) for all integer lists.""",
        """from water import level
from audit import replay
assert level([2,-6,9])==replay([2,-6,9])==4
assert level([])==0""",
        """import itertools
for k in range(7):
 for a in itertools.product([-3,0,2],repeat=k):
  v=list(a)
  assert level(v)==replay(v)==-min(itertools.accumulate(a,initial=0))
  assert v==list(a)""",
    ),
    "plateau": Case(
        "project",
        ("runs.py", "lengths.py"),
        """In runs.py implement blocks(x) returning the list of lengths of maximal contiguous constant runs of integers in x. In lengths.py implement sizes(x) independently using itertools.groupby. Return [] on empty input.
blocks(x) == sizes(x) for all integer lists.""",
        """from runs import blocks
from lengths import sizes
assert blocks([1,1,2,1])==sizes([1,1,2,1])==[2,1,1]
assert sizes([])==[]""",
        """import itertools
for k in range(7):
 for a in itertools.product([0,2,-1],repeat=k):
  v=list(a)
  assert blocks(v)==sizes(v)==[len(list(g)) for _,g in itertools.groupby(a)]
  assert v==list(a)""",
    ),
    "distance": Case(
        "science",
        ("metric.py",),
        """Implement radial(x,y) giving the Euclidean length of two finite real coordinates with representable result. Relative tolerance 1e-7 or absolute 1e-9, including very large coordinates.
Reference: radial(x,y) ~= sqrt(x*x+y*y) for all real numbers.""",
        """from metric import radial
assert radial(3.,4.)==5. and radial(0.,0.)==0.""",
        """import math
for x,y in [(-2e215,3e214),(1e175,-4e198),(-4.3,1e-13),(0.,-2e277),(2.5e-14,4.7)]:
 assert math.isclose(radial(x,y),math.hypot(x,y),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "attenuation": Case(
        "science",
        ("loss.py",),
        """Implement response(x) as one minus the exponential of minus the absolute value of a finite float x, times 1e8. Relative tolerance 1e-7 or absolute 1e-9. Preserve very small changes.
Reference: response(x) ~= 100*100*100*100*(1-exp(-abs(x))) for all real numbers.""",
        """from loss import response
assert response(0.)==0. and abs(response(1.)-63212055.882855766)<1e-5""",
        """import math
for x in [9e-17,-4e-16,3e-11,-2e-8,1e-4,-2.,20.,1200.]:
 assert math.isclose(response(x),-1e8*math.expm1(-abs(x)),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
}


def settings(arm, model):
    return {**pilot.settings("recursive", model), "swarm_joint": arm == "recursive"}


def study():
    stack = pilot.study()
    for name, value in (
        ("CASES", CASES),
        ("ROOT", ROOT),
        ("SHARDS", 5),
        ("settings", settings),
    ):
        stack.enter_context(patch.object(run, name, value))
    return stack


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["joint_policy/run.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Exploratory. Six task clusters. Two-sided sign test p < 0.05/3 and strictly positive per model and domain cannot be established on six clusters. No exclusions or retries."
    )
    frozen["preview"] = (
        "Only swarm_joint varies. Both use the previously delivered recovery policy and public contracts."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                compile(c.public + "\n" + c.independent, "tests", "exec")
            run.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").exists():
            raise ValueError("prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await run.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("explicit --live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.joint_policy.run",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(run.SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: run.SHARDS]:
                await run.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
