"""Freeze a paired module-draft ablation. Two development and two unseen tasks."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.unified_runtime import projects as p

OUT = Path(__file__).parent / "runs"
NEW = {
    "telemetry": {
        "task": """Implement two Python modules. In readings.py implement latest(rows) for a one-pass iterable of (device, integer timestamp, reading) returning a dict device -> (timestamp, reading). Greatest timestamp wins, last arrival wins ties. Keep None readings. In rollup.py implement summarize(rows, since) using latest from readings. Return (count, mean) of latest non-None readings at timestamps >= since. Return (0, None) when none are eligible. Never mutate input.""",
        "modules": {
            "readings": [
                "from readings import latest\nassert latest([('a',1,5),('a',2,3)])=={'a':(2,3)}"
            ],
            "rollup": [
                "from rollup import summarize\nassert summarize([('a',1,2),('b',1,4)],1)==(2,3)"
            ],
        },
        "hidden": """from readings import latest
from rollup import summarize
assert latest(iter([('x',4,1),('x',4,None),('x',3,2)]))=={'x':(4,None)}
assert summarize(iter([('x',4,1),('x',4,None),('x',3,2),('y',3,4),('z',4,0)]),4)==(1,0)
assert summarize(iter([]),0)==(0,None)
assert summarize([('x',4,1),('x',5,None)],4)==(0,None)""",
    },
    "calibration": {
        "task": """Implement two Python modules. In bins.py implement bucket(p, n) returning the index of the equal-width bin in [0,1] for a probability p. Bins are left-inclusive, with 1 included in the last bin. n is a positive integer. In metrics.py implement ece(rows, n) returning weighted expected calibration error, using bucket from bins. rows is a one-pass iterable of (probability, binary label, nonnegative weight). Sum the absolute difference between weighted mean probability and weighted positive fraction in each bin multiplied by that bin's share of total weight. Skip zero-weight bins and return 0 for zero total. Use only stdlib.""",
        "modules": {
            "bins": ["from bins import bucket\nassert bucket(0.7,2)==1"],
            "metrics": [
                "from metrics import ece\nassert abs(ece([(0.25,1,1)],2)-0.75)<1e-10"
            ],
        },
        "hidden": """from bins import bucket
from metrics import ece
assert [bucket(p,4) for p in (0,0.25,0.75,1)]==[0,1,3,3]
assert ece(iter([]),4)==0 and ece([(1,0,0)],3)==0
assert abs(ece(iter([(0,1,1),(.25,0,2),(.5,0,3),(1,1,2)]),2)-.25)<1e-9
assert abs(ece(iter([(.5,1,2),(1,0,1)]),2))<1e-9""",
    },
}


def settings(case, model, enabled):
    return dict(p_settings(case, model, True), swarm_module_drafts=enabled)


def manifest():
    return dict(p_manifest(), extension=p.run.fingerprint(Path(__file__).read_text()))


p_settings = p.settings
p_manifest = p.manifest


async def run(action):
    with (
        patch.object(p, "OUT", OUT),
        patch.object(p, "TASKS", {**p.TASKS, **NEW}),
        patch.object(p, "settings", settings),
        patch.object(p, "manifest", manifest),
    ):
        await p.main(action)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
